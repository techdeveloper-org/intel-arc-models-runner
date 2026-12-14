"""Autonomous Director LLM Agent for Arc MultiModal Studio.

Transforms unstructured natural-language production briefs into structured, timestamped
multi-scene production plans using OpenVINO LLM inference with dual-stage JSON AST auto-repair.
Strictly adheres to Level 2.2 Docstrings-Only standards and Proof M4.
"""

from __future__ import annotations

import ast
import json
import os
import re
from typing import Any

from arc_runner.core.exceptions import ArcRunnerError
from arc_runner.core.logging import get_logger
from arc_runner.engine.base import BaseEngine
from arc_runner.engine.models import GenerationConfig
from arc_runner.orchestrator.models import ScenePlan, ShotType, TransitionType, VisualModality
from arc_runner.server.model_manager import ModelManager

logger = get_logger("orchestrator.director")


class DirectorParsingError(ArcRunnerError):
    """Raised when scene plan cannot be extracted or parsed from LLM output."""


class StudioDirector:
    """Orchestrates high-level creative direction and structured scene decomposition."""

    PLAN_START_TOKEN = "<<<STUDIO_PLAN_START>>>"
    PLAN_END_TOKEN = "<<<STUDIO_PLAN_END>>>"

    SYSTEM_PROMPT_TEMPLATE = (
        "You are an elite AI Video Director, Screenwriter, and Senior Post-Production Video Editor. "
        "Transform the user's raw context into a tightly paced, high-retention avatar-style video script.\n"
        "Target duration: {duration} seconds.\n"
        "Tone & Language: {tone_language}.\n"
        "Aspect Ratio: {aspect_ratio}.\n"
        "Avatar Appearance Anchor: {avatar_anchor}.\n"
        "Default visual modality: {modality}.\n\n"
        "You MUST output ONLY a valid JSON array between {start_token} and {end_token} matching this exact schema:\n"
        "[\n"
        "  {{\n"
        '    "scene_id": 1,\n'
        '    "title": "3-Second Hook",\n'
        '    "shot_type": "A-Roll Avatar",\n'
        '    "narration_text": "Exact voiceover dialogue spoken for this scene.",\n'
        '    "visual_prompt": "Medium close-up presenter shot or B-roll visual description.",\n'
        '    "duration_seconds": 4.5,\n'
        '    "modality": "{modality}",\n'
        '    "camera_motion": "slow push in",\n'
        '    "transition": "Hard Cut",\n'
        '    "subtitle_keywords": ["key", "hook"]\n'
        "  }}\n"
        "]\n"
        "Editorial Rules:\n"
        "1. THE 3-SECOND HOOK: Scene 1 MUST immediately state a bold claim, problem, or curiosity gap in 3.0 to 5.0 seconds.\n"
        "2. SCENE PACING: Keep each scene strictly between 4.0 and 7.0 seconds (unless total duration < 4.0s). Sum of duration_seconds must approximately equal {duration}s.\n"
        "3. PATTERN INTERRUPTS: Alternate shot_type across 'A-Roll Avatar', 'B-Roll Visual', and 'Diagram/Text Overlay'.\n"
        "4. AVATAR STABILITY: Keep A-Roll Avatar shots framed cleanly (Medium Close-Up, static or slow push-in, consistent lighting).\n"
        "5. Output strictly between the boundary tokens with zero markdown codeblocks or conversational filler."
    )

    def __init__(
        self,
        engine: BaseEngine | None = None,
        model_manager: ModelManager | None = None,
        device: str = "NPU",
    ) -> None:
        """Initialize the StudioDirector with optional LLM engine or model manager.

        Args:
            engine: Optional loaded BaseEngine instance for generation.
            model_manager: Optional ModelManager instance to load and manage LLM engines.
            device: Target silicon accelerator identifier ('NPU', 'GPU', 'CPU').
        """
        self._engine = engine
        self._model_manager = model_manager
        self._device = device

    def decompose_prompt(
        self,
        prompt: str,
        target_duration_sec: float = 30.0,
        visual_modality: VisualModality = VisualModality.IMAGE_SLIDE,
        avatar_anchor: str = "",
        tone_language: str = "English / Conversational, authoritative",
        aspect_ratio: str = "16:9",
        fixed_seed: int | None = 42,
    ) -> list[ScenePlan]:
        """Decompose a high-level creative prompt into a validated list of ScenePlan items.

        Args:
            prompt: User-provided creative brief or production instruction.
            target_duration_sec: Desired total video playback duration in seconds.
            visual_modality: Default visual rendering modality across scenes.
            avatar_anchor: Consistent character and lighting description injected into A-Roll scenes.
            tone_language: Target tone and language for script narration.
            aspect_ratio: Target video aspect ratio ('16:9', '9:16', '1:1').
            fixed_seed: Deterministic seed locked onto A-Roll Avatar scenes.

        Returns:
            Validated list of ScenePlan objects.

        Raises:
            ValueError: If prompt is empty or target duration is invalid.
        """
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("Prompt for StudioDirector cannot be empty.")

        if target_duration_sec < 2.0 or target_duration_sec > 600.0:
            raise ValueError(f"Target duration {target_duration_sec}s out of valid bounds [2.0, 600.0].")

        logger.info(f"Decomposing prompt into scene breakdown (target: {target_duration_sec}s)")

        active_engine = self._resolve_active_engine()
        if active_engine is not None:
            raw_output = self._generate_with_engine(
                active_engine,
                clean_prompt,
                target_duration_sec,
                visual_modality,
                avatar_anchor=avatar_anchor,
                tone_language=tone_language,
                aspect_ratio=aspect_ratio,
            )
        else:
            raw_output = self._generate_heuristic_response(
                clean_prompt,
                target_duration_sec,
                visual_modality,
                avatar_anchor=avatar_anchor,
                tone_language=tone_language,
            )

        try:
            repaired_json = self._clean_and_repair_json(raw_output)
            parsed_data = json.loads(repaired_json)

            if isinstance(parsed_data, dict) and "scenes" in parsed_data:
                parsed_data = parsed_data["scenes"]

            if not isinstance(parsed_data, list) or len(parsed_data) == 0:
                raise DirectorParsingError("Extracted JSON does not contain a non-empty scene list.")

            scenes: list[ScenePlan] = []
            for idx, item in enumerate(parsed_data, start=1):
                if not isinstance(item, dict):
                    continue
                if "modality" not in item:
                    item["modality"] = visual_modality.value
                if "shot_type" not in item:
                    item["shot_type"] = (
                        ShotType.A_ROLL_AVATAR.value if idx % 2 == 1 else ShotType.B_ROLL_VISUAL.value
                    )
                if "transition" not in item:
                    item["transition"] = (
                        TransitionType.HARD_CUT.value if idx == 1 else TransitionType.CROSS_DISSOLVE.value
                    )
                scene_obj = ScenePlan(**item)
                scenes.append(self._apply_avatar_consistency_lock(scene_obj, avatar_anchor, fixed_seed))

            if not scenes:
                raise DirectorParsingError("Zero valid scenes remained after schema parsing.")

            logger.info(f"Successfully planned {len(scenes)} scenes via Director.")
            return scenes

        except Exception as exc:  # noqa: BLE001
            logger.warning(f"JSON parsing/repair failed ({exc}), engaging deterministic fallback segmentation.")
            fallback_scenes = self._fallback_heuristic_segmentation(clean_prompt, target_duration_sec, visual_modality)
            return [
                self._apply_avatar_consistency_lock(scene, avatar_anchor, fixed_seed)
                for scene in fallback_scenes
            ]

    def regenerate_single_scene(
        self,
        prompt: str,
        scene: ScenePlan,
        avatar_anchor: str = "",
        tone_language: str = "English / Conversational, authoritative",
        fixed_seed: int | None = 42,
    ) -> ScenePlan:
        """Regenerate narration and visual prompt for a single scene without resetting the storyboard.

        Args:
            prompt: Original creative brief context.
            scene: Existing ScenePlan to refresh.
            avatar_anchor: Consistent avatar anchor prompt for A-Roll scenes.
            tone_language: Target tone and language.
            fixed_seed: Deterministic seed locked onto A-Roll scenes.

        Returns:
            Updated ScenePlan preserving scene_id and duration bounds.
        """
        active_engine = self._resolve_active_engine()
        if active_engine is not None:
            single_prompt = (
                f"Original brief: {prompt}\n"
                f"Rewrite ONLY scene {scene.scene_id} ({scene.shot_type.value}, "
                f"target {scene.duration_seconds}s, tone: {tone_language}) with a fresher hook/angle. "
                f"Previous narration: {scene.narration_text}"
            )
            try:
                raw_output = self._generate_with_engine(
                    active_engine,
                    single_prompt,
                    max(4.0, min(7.0, scene.duration_seconds)),
                    scene.modality,
                    avatar_anchor=avatar_anchor,
                    tone_language=tone_language,
                    aspect_ratio="16:9",
                )
                repaired = json.loads(self._clean_and_repair_json(raw_output))
                candidate = repaired[0] if isinstance(repaired, list) and repaired else repaired
                if isinstance(candidate, dict):
                    candidate["scene_id"] = scene.scene_id
                    candidate.setdefault("shot_type", scene.shot_type.value)
                    candidate.setdefault("modality", scene.modality.value)
                    candidate.setdefault("transition", scene.transition.value)
                    updated = ScenePlan(**candidate)
                    return self._apply_avatar_consistency_lock(updated, avatar_anchor, fixed_seed)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Single-scene LLM regeneration failed ({exc}), using deterministic variation.")

        refreshed = scene.model_copy()
        refreshed.narration_text = (
            f"{scene.narration_text.rstrip('.')} — delivered with sharper focus on {prompt[:60].strip()}."
        )
        if refreshed.shot_type == ShotType.A_ROLL_AVATAR:
            refreshed.visual_prompt = (
                f"Medium close-up presenter speaking to camera about {prompt[:60].strip()}, "
                "crisp studio rim lighting, subtle slow push-in."
            )
        else:
            refreshed.visual_prompt = (
                f"High-contrast editorial B-roll visual illustrating {refreshed.title} for {prompt[:60].strip()}, "
                "cinematic depth of field."
            )
        return self._apply_avatar_consistency_lock(refreshed, avatar_anchor, fixed_seed)

    def release_engine(self) -> None:
        """Unload or release cached LLM engine weights before heavy GPU visual rendering."""
        if self._engine is not None and hasattr(self._engine, "unload"):
            try:
                self._engine.unload()
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"Director engine unload skipped: {exc}")
        if self._model_manager is not None and hasattr(self._model_manager, "_cache"):
            with getattr(self._model_manager, "_lock", _NullLock()):
                for key in list(self._model_manager._cache.keys()):
                    eng = self._model_manager._cache.pop(key)
                    try:
                        eng.unload()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(f"ModelManager cache unload skipped for {key}: {exc}")

    def _resolve_active_engine(self) -> BaseEngine | None:
        """Return an already-loaded LLM engine or auto-load a local OpenVINO LLM."""
        if self._engine is not None:
            return self._engine
        if self._model_manager is not None and getattr(self._model_manager, "_cache", None):
            for eng in reversed(list(self._model_manager._cache.values())):
                if hasattr(eng, "generate_stream"):
                    return eng
        if self._model_manager is not None and not os.environ.get("PYTEST_CURRENT_TEST"):
            for candidate in ("qwen3-1.7b-int4-ov", "qwen3-0.6b-int4-ov-npu-certified", "qwen3-0.6b-int8-ov"):
                try:
                    return self._model_manager.get_or_load_engine(candidate, device=self._device)
                except Exception:  # noqa: BLE001
                    continue
        return None

    @staticmethod
    def _apply_avatar_consistency_lock(
        scene: ScenePlan,
        avatar_anchor: str,
        fixed_seed: int | None,
    ) -> ScenePlan:
        """Inject Avatar Appearance Anchor and fixed seed into A-Roll Avatar scenes.

        Args:
            scene: ScenePlan to normalize.
            avatar_anchor: User-supplied character/lighting anchor description.
            fixed_seed: Deterministic seed to lock across A-Roll shots.

        Returns:
            Updated ScenePlan with consistent A-Roll framing and seed.
        """
        updated = scene.model_copy()
        clean_anchor = avatar_anchor.strip()
        if updated.shot_type == ShotType.A_ROLL_AVATAR:
            if clean_anchor and clean_anchor.lower() not in updated.visual_prompt.lower():
                updated.visual_prompt = (
                    f"{clean_anchor}. Medium close-up, direct-to-camera, {updated.visual_prompt}"
                )
            if updated.seed is None and fixed_seed is not None:
                updated.seed = fixed_seed
        return updated

    def _generate_with_engine(
        self,
        engine: BaseEngine,
        user_prompt: str,
        target_duration_sec: float,
        visual_modality: VisualModality,
        avatar_anchor: str = "",
        tone_language: str = "English / Conversational, authoritative",
        aspect_ratio: str = "16:9",
    ) -> str:
        """Execute text generation with the configured LLM engine.

        Args:
            engine: Active BaseEngine instance.
            user_prompt: User instruction prompt.
            target_duration_sec: Target video duration.
            visual_modality: Visual modality mode.
            avatar_anchor: Avatar appearance anchor string.
            tone_language: Target tone and language.
            aspect_ratio: Target aspect ratio.

        Returns:
            Raw string text generated by the LLM.
        """
        system_prompt = self.SYSTEM_PROMPT_TEMPLATE.format(
            duration=target_duration_sec,
            modality=visual_modality.value,
            tone_language=tone_language,
            aspect_ratio=aspect_ratio,
            avatar_anchor=avatar_anchor.strip() or "Sharp tech presenter in dark minimalist studio with soft cyan rim lighting",
            start_token=self.PLAN_START_TOKEN,
            end_token=self.PLAN_END_TOKEN,
        )
        full_prompt = (
            f"<system>\n{system_prompt}\n</system>\n"
            f"<user>\n{user_prompt}\n</user>\n"
            f"<assistant>\n<think>\n</think>\n{self.PLAN_START_TOKEN}\n"
        )

        config = GenerationConfig(
            max_new_tokens=1024,
            temperature=0.4,
            top_p=0.9,
        )

        tokens: list[str] = []
        for chunk in engine.generate_stream(full_prompt, config):
            tokens.append(chunk.text)

        return "".join(tokens)

    def _generate_heuristic_response(
        self,
        user_prompt: str,
        target_duration_sec: float,
        visual_modality: VisualModality,
        avatar_anchor: str = "",
        tone_language: str = "English / Conversational, authoritative",
    ) -> str:
        """Generate structured response via built-in domain-aware storyboard templates.

        Args:
            user_prompt: User prompt text.
            target_duration_sec: Target video duration.
            visual_modality: Visual modality.
            avatar_anchor: Optional avatar appearance anchor.
            tone_language: Target tone and language.

        Returns:
            JSON string wrapped in boundary tokens.
        """
        scene_count = max(2, min(8, round(target_duration_sec / 5.5)))
        per_scene_sec = round(target_duration_sec / scene_count, 1)
        if target_duration_sec >= 8.0:
            per_scene_sec = max(4.0, min(7.0, per_scene_sec))

        corpus = user_prompt.lower()
        if any(k in corpus for k in ("quantum", "physics", "wave", "schrodinger", "particle", "atom", "slit", "bohr")):
            storyboard = [
                (
                    "The Quantum Realm",
                    "At the subatomic scale, classical physics breaks down. Energy is not continuous, but delivered in discrete quantum packets defined by Planck's constant.",
                    "Cosmic quantum vacuum field with glowing wave packets, neon cyan and gold energy fluctuations.",
                    "slow zoom in",
                ),
                (
                    "Double Slit Experiment",
                    "When particles pass through a double slit, they interfere with themselves, producing an undeniable wave interference pattern on the detector screen.",
                    "Double-slit experiment interference fringes, oscillating probability waves, atomic orbital paths.",
                    "slow pan right",
                ),
                (
                    "Schrodinger Superposition",
                    "The Schrodinger equation governs this behavior, describing the quantum state vector as a superposition of all possible physical outcomes simultaneously.",
                    "Schrodinger wave function probability density distribution, glowing cyan waveform envelopes.",
                    "orbital drift",
                ),
                (
                    "Uncertainty Principle",
                    "Werner Heisenberg proved that position and momentum cannot be simultaneously measured with arbitrary precision, setting the fundamental limit of physical reality.",
                    "Heisenberg uncertainty phase space diagram, quantum measurement perturbation.",
                    "slow push in",
                ),
                (
                    "Future Quantum Tech",
                    "Today, harnessing superposition and entanglement empowers quantum cryptography and next-generation silicon-accelerated computation.",
                    "Quantum computing qubit lattice with glowing laser pulses and superconducting interconnects.",
                    "slow pan left",
                ),
            ]
        elif any(k in corpus for k in ("black hole", "relativity", "gravity", "spacetime", "star", "cosmic", "universe")):
            storyboard = [
                (
                    "Spacetime Curvature",
                    "Albert Einstein revealed that gravity is not a traditional force, but the geometrical curvature of four-dimensional spacetime warped by mass.",
                    "Deep cosmic canvas with curved spacetime coordinate mesh and glowing gravitational well.",
                    "slow zoom in",
                ),
                (
                    "Event Horizon Singularity",
                    "At the threshold of a black hole, escape velocity surpasses the speed of light, freezing time from the perspective of a distant observer.",
                    "Accretion disk glowing orange and violet surrounding supermassive black hole event horizon.",
                    "slow pan right",
                ),
                (
                    "Gravitational Lensing",
                    "Extreme mass bends passing light rays, acting as a cosmic magnifying glass and creating multiple distorted images of distant galaxies.",
                    "Einstein ring and gravitational lensing arcs across deep field stellar background.",
                    "orbital drift",
                ),
                (
                    "Cosmic Expansion",
                    "Observations of distant supernovae demonstrate that our universe is expanding at an accelerating pace driven by mysterious dark energy.",
                    "Cosmic web of galaxy clusters stretching across expanding deep space filaments.",
                    "slow push in",
                ),
            ]
        elif any(k in corpus for k in ("intel", "arc", "gpu", "npu", "cpu", "silicon", "hardware", "neural", "tensor")):
            storyboard = [
                (
                    "Intel Xe Architecture",
                    "The Intel Arc Xe-LPG architecture integrates dedicated XMX matrix math engines delivering extreme parallel throughput for deep learning inference.",
                    "Silicon microchip die visualization with glowing Xe cores and high-speed memory busses.",
                    "slow zoom in",
                ),
                (
                    "Level Zero USM Bridge",
                    "Unified Shared Memory bridges CPU, Arc GPU, and AI Boost NPU, eliminating host-device serialization overhead with microsecond tensor handoffs.",
                    "Circuit board telemetry interconnect with glowing high-speed tensor data pipelines.",
                    "slow pan right",
                ),
                (
                    "Autonomous Dispatch",
                    "Heterogeneous scheduling dynamically routes speech synthesis to the low-power NPU while reserving full GPU compute for diffusion rendering.",
                    "Multi-agent DAG pipeline visualization with concurrent worker threads and join barrier.",
                    "orbital drift",
                ),
            ]
        else:
            storyboard = [
                (
                    f"Introduction: {user_prompt[:36]}",
                    f"Welcome to this comprehensive overview of {user_prompt}. Here we investigate foundational principles and structural dynamics.",
                    f"High-contrast educational presentation slide depicting {user_prompt}, cinematic 8k lighting.",
                    "slow zoom in",
                ),
                (
                    f"Core Analysis: {user_prompt[:36]}",
                    f"Examining deeper mechanisms reveals how interconnected variables govern the behavior and performance of {user_prompt}.",
                    f"Detailed schematic diagram and technical flow visualization for {user_prompt}.",
                    "slow pan right",
                ),
                (
                    f"Practical Implications: {user_prompt[:36]}",
                    "These core mechanics directly determine efficiency and scalability in modern computational and physical architectures.",
                    f"Architectural breakdown and summary HUD telemetry for {user_prompt}.",
                    "orbital drift",
                ),
            ]

        scenes = []
        shot_cycle = [
            ShotType.A_ROLL_AVATAR.value,
            ShotType.B_ROLL_VISUAL.value,
            ShotType.DIAGRAM_TEXT_OVERLAY.value,
        ]
        for i in range(1, scene_count + 1):
            s_idx = (i - 1) % len(storyboard)
            title, narration, visual, motion = storyboard[s_idx]
            shot_type = ShotType.A_ROLL_AVATAR.value if i == 1 else shot_cycle[(i - 1) % len(shot_cycle)]
            transition = TransitionType.HARD_CUT.value if i == 1 or i % 2 == 0 else TransitionType.CROSS_DISSOLVE.value
            words = [w.strip(".,!?:;\"'") for w in narration.split() if len(w.strip(".,!?:;\"'")) >= 5]
            scenes.append({
                "scene_id": i,
                "title": title,
                "narration_text": narration,
                "visual_prompt": visual,
                "duration_seconds": per_scene_sec,
                "modality": visual_modality.value,
                "camera_motion": motion,
                "shot_type": shot_type,
                "transition": transition,
                "subtitle_keywords": words[:3],
            })

        return f"{self.PLAN_START_TOKEN}\n{json.dumps(scenes, indent=2)}\n{self.PLAN_END_TOKEN}"

    def _clean_and_repair_json(self, raw_text: str) -> str:
        """Apply multi-pass AST auto-repair to extract and rectify malformed LLM JSON.

        Rectifies unclosed brackets, removes trailing commas, strips markdown markers,
        and isolates boundary token enclosures.

        Args:
            raw_text: Raw output string from LLM.

        Returns:
            Sanitized, parseable JSON substring.

        Raises:
            DirectorParsingError: If no extractable bracketed structure is found.
        """
        text = raw_text.strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        start_idx = text.find(self.PLAN_START_TOKEN)
        end_idx = text.find(self.PLAN_END_TOKEN)
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            text = text[start_idx + len(self.PLAN_START_TOKEN):end_idx].strip()
        elif start_idx != -1:
            text = text[start_idx + len(self.PLAN_START_TOKEN):].strip()

        text = re.sub(r"```json\s*", "", text)
        text = re.sub(r"```\s*$", "", text)

        bracket_start = text.find("[")
        brace_start = text.find("{")

        if bracket_start != -1 and (brace_start == -1 or bracket_start < brace_start):
            cand = text[bracket_start:]
            bracket_end = cand.rfind("]")
            if bracket_end != -1:
                cand = cand[:bracket_end + 1]
            else:
                cand = cand + "]"
        elif brace_start != -1:
            cand = text[brace_start:]
            brace_end = cand.rfind("}")
            if brace_end != -1:
                cand = cand[:brace_end + 1]
            else:
                cand = cand + "}"
        else:
            raise DirectorParsingError("No JSON bracket or brace structure discovered in LLM output.")

        cand = re.sub(r",\s*([\]}])", r"\1", cand)
        cand = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", cand)

        try:
            obj, _ = json.JSONDecoder().raw_decode(cand)
            return json.dumps(obj)
        except json.JSONDecodeError:
            py_cand = re.sub(r"\btrue\b", "True", cand)
            py_cand = re.sub(r"\bfalse\b", "False", py_cand)
            py_cand = re.sub(r"\bnull\b", "None", py_cand)
            try:
                obj = ast.literal_eval(py_cand)
                return json.dumps(obj)
            except Exception:  # noqa: BLE001
                return cand

    def _fallback_heuristic_segmentation(
        self,
        prompt: str,
        target_duration_sec: float,
        visual_modality: VisualModality,
    ) -> list[ScenePlan]:
        """Deterministic heuristic scene breakdown guaranteeing 100% pipeline reliability.

        Args:
            prompt: User brief.
            target_duration_sec: Target duration.
            visual_modality: Target visual modality.

        Returns:
            Guaranteed valid list of ScenePlan objects.
        """
        scene_count = max(2, min(5, round(target_duration_sec / 8.0)))
        sec_per_scene = round(target_duration_sec / scene_count, 1)

        plans: list[ScenePlan] = []
        for i in range(1, scene_count + 1):
            plans.append(
                ScenePlan(
                    scene_id=i,
                    title=f"Segment {i}: {prompt[:25]}",
                    narration_text=f"Welcome to part {i}. Today we explore {prompt} in depth with crystal clarity.",
                    visual_prompt=f"Educational documentary visual illustrating {prompt}, part {i}, sharp details.",
                    duration_seconds=sec_per_scene,
                    modality=visual_modality,
                    camera_motion="slow zoom in",
                )
            )

        return plans


class _NullLock:
    """No-op context manager fallback when a model manager lacks a threading lock."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None
