/**
 * Intel Arc Model Studio - Application shell behaviour.
 *
 * Owns the chrome the studio tabs do not: command palette, sidebar rail and
 * drawer state, breadcrumb, toasts and the global keyboard map. It never
 * touches model, chat or telemetry state - app.js owns all of that - and it
 * only ever reads the DOM that app.js already renders.
 */

(function () {
    'use strict';

    const STORAGE_KEY = 'arc-runner-shell';
    const NAV_COMMANDS = [];
    let paletteState = { items: [], index: 0, open: false, lastFocus: null };

    /**
     * Read the persisted shell preferences (rail state, recent jumps).
     *
     * @returns {{collapsed: boolean}}
     */
    function readPrefs() {
        try {
            const raw = window.localStorage.getItem(STORAGE_KEY);
            return raw ? JSON.parse(raw) : {};
        } catch (_) {
            return {};
        }
    }

    /**
     * Persist one shell preference without clobbering the others.
     *
     * @param {string} key Preference name.
     * @param {unknown} value Preference value.
     */
    function writePref(key, value) {
        const prefs = readPrefs();
        prefs[key] = value;
        try {
            window.localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs));
        } catch (_) {
            /* Storage can be blocked; the shell still works for this session. */
        }
    }

    /**
     * Show a transient toast in the bottom-right stack.
     *
     * @param {string} message Human readable message.
     * @param {{tone?: 'info'|'success'|'warn'|'error', timeout?: number}} [options] Presentation options.
     */
    function toast(message, options) {
        const opts = options || {};
        const stack = document.getElementById('toast-stack');
        if (!stack) return;
        const node = document.createElement('div');
        node.className = 'toast';
        node.dataset.tone = opts.tone || 'info';
        node.setAttribute('role', opts.tone === 'error' ? 'alert' : 'status');

        const text = document.createElement('span');
        text.className = 'toast-text';
        text.textContent = message;
        node.appendChild(text);

        const close = document.createElement('button');
        close.type = 'button';
        close.className = 'toast-close';
        close.setAttribute('aria-label', 'Dismiss notification');
        close.textContent = '\u00d7';
        close.addEventListener('click', () => node.remove());
        node.appendChild(close);

        stack.appendChild(node);
        window.setTimeout(() => node.remove(), opts.timeout || 4200);
    }

    /**
     * Collect the jump targets and actions the palette can offer.
     *
     * @returns {Array<{label: string, meta: string, group: string, icon: Node|null, run: Function}>} Commands.
     */
    function collectCommands() {
        const commands = [];
        document.querySelectorAll('.nav-item').forEach((item) => {
            const label = (item.textContent || '').trim();
            const href = item.getAttribute('href');
            if (!label || !href) return;
            const svg = item.querySelector('svg');
            commands.push({
                label,
                meta: 'Go',
                group: 'Screens',
                icon: svg ? svg.cloneNode(true) : null,
                run: () => window.location.assign(href)
            });
            NAV_COMMANDS.push({ label, href });
        });

        commands.push({
            label: 'Free cached memory',
            meta: 'Action',
            group: 'Actions',
            icon: null,
            run: () => {
                const button = document.getElementById('btn-unload-memory');
                if (button) button.click();
            }
        });
        commands.push({
            label: 'Collapse or expand sidebar',
            meta: 'Ctrl B',
            group: 'Actions',
            icon: null,
            run: () => toggleRail()
        });
        commands.push({
            label: 'Open API documentation',
            meta: '/docs',
            group: 'Actions',
            icon: null,
            run: () => window.open('/docs', '_blank', 'noopener')
        });
        return commands;
    }

    let ALL_COMMANDS = [];

    /**
     * Score a command against the query using an ordered-subsequence match.
     *
     * @param {string} haystack Command label lowercased.
     * @param {string} needle Query lowercased.
     * @returns {number} Score; 0 means no match.
     */
    function score(haystack, needle) {
        if (!needle) return 1;
        if (haystack.startsWith(needle)) return 100 - haystack.length;
        let hi = 0;
        let hits = 0;
        for (const ch of needle) {
            const at = haystack.indexOf(ch, hi);
            if (at === -1) return 0;
            hits += 1;
            hi = at + 1;
        }
        return hits;
    }

    function paletteNodes() {
        return {
            root: document.getElementById('command-palette'),
            input: document.getElementById('palette-input'),
            list: document.getElementById('palette-list')
        };
    }

    /**
     * Render the filtered command list into the palette.
     */
    function renderPalette() {
        const { root, list } = paletteNodes();
        if (!root || !list) return;
        const query = (document.getElementById('palette-input') || {}).value || '';
        const needle = query.trim().toLowerCase();
        const matched = ALL_COMMANDS
            .map((cmd) => ({ cmd, s: Math.max(score(cmd.label.toLowerCase(), needle), needle ? score(cmd.group.toLowerCase(), needle) / 4 : 1) }))
            .filter((row) => row.s > 0)
            .sort((a, b) => b.s - a.s)
            .map((row) => row.cmd);

        paletteState.items = matched;
        if (paletteState.index >= matched.length) paletteState.index = 0;
        list.innerHTML = '';

        if (!matched.length) {
            const empty = document.createElement('li');
            empty.className = 'palette-empty';
            empty.textContent = 'No screen or action matches that.';
            list.appendChild(empty);
            return;
        }

        let lastGroup = '';
        matched.forEach((cmd, i) => {
            if (cmd.group !== lastGroup) {
                lastGroup = cmd.group;
                const heading = document.createElement('li');
                heading.className = 'palette-group-label';
                heading.textContent = cmd.group;
                heading.setAttribute('role', 'presentation');
                list.appendChild(heading);
            }
            const item = document.createElement('li');
            item.className = 'palette-item';
            item.id = 'palette-item-' + i;
            item.setAttribute('role', 'option');
            item.setAttribute('aria-selected', i === paletteState.index ? 'true' : 'false');
            if (cmd.icon) item.appendChild(cmd.icon);
            const label = document.createElement('span');
            label.textContent = cmd.label;
            item.appendChild(label);
            const meta = document.createElement('span');
            meta.className = 'palette-item-meta';
            meta.textContent = cmd.meta;
            item.appendChild(meta);
            item.addEventListener('mousemove', () => {
                if (paletteState.index === i) return;
                paletteState.index = i;
                highlight();
            });
            item.addEventListener('click', () => runCommand(cmd));
            list.appendChild(item);
        });
        highlight();
    }

    /**
     * Move the aria-selected marker to the current index and keep it visible.
     */
    function highlight() {
        const { input } = paletteNodes();
        document.querySelectorAll('.palette-item').forEach((item, i) => {
            item.setAttribute('aria-selected', i === paletteState.index ? 'true' : 'false');
        });
        const active = document.getElementById('palette-item-' + paletteState.index);
        if (active) {
            active.scrollIntoView({ block: 'nearest' });
            if (input) input.setAttribute('aria-activedescendant', active.id);
        }
    }

    /**
     * Execute one palette command and close the palette.
     *
     * @param {{run: Function}} cmd Command to run.
     */
    function runCommand(cmd) {
        closePalette();
        window.setTimeout(() => cmd.run(), 0);
    }

    /**
     * Open the command palette and focus its input.
     */
    function openPalette() {
        const { root, input } = paletteNodes();
        if (!root || !input) return;
        ALL_COMMANDS = ALL_COMMANDS.length ? ALL_COMMANDS : collectCommands();
        paletteState.open = true;
        paletteState.index = 0;
        paletteState.lastFocus = document.activeElement;
        root.hidden = false;
        input.value = '';
        renderPalette();
        input.focus();
    }

    /**
     * Close the palette and restore focus to the previously focused element.
     */
    function closePalette() {
        const { root, input } = paletteNodes();
        if (!root) return;
        paletteState.open = false;
        root.hidden = true;
        if (input) input.value = '';
        const back = paletteState.lastFocus;
        if (back && typeof back.focus === 'function') back.focus();
    }

    /**
     * Toggle the sidebar between the full panel and the icon rail.
     */
    function toggleRail() {
        const layout = document.querySelector('.app-layout');
        if (!layout) return;
        layout.classList.toggle('sidebar-collapsed');
    }

    /**
     * Keep the collapse button honest about which state it produces.
     */
    function syncRailState() {
        const layout = document.querySelector('.app-layout');
        const button = document.getElementById('btn-toggle-sidebar');
        if (!layout || !button) return;
        const collapsed = layout.classList.contains('sidebar-collapsed');
        button.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
        button.setAttribute('aria-label', collapsed ? 'Expand sidebar' : 'Collapse sidebar');
        button.title = collapsed ? 'Expand sidebar (Ctrl B)' : 'Collapse sidebar (Ctrl B)';
        writePref('collapsed', collapsed);
    }

    /**
     * Close the mobile navigation drawer.
     */
    function closeDrawer() {
        const layout = document.querySelector('.app-layout');
        const button = document.getElementById('btn-nav-drawer');
        if (!layout) return;
        layout.classList.remove('nav-open');
        if (button) button.setAttribute('aria-expanded', 'false');
    }

    /**
     * Publish the active workspace on <body> so the stylesheet can give one
     * workspace the viewport (chat) without changing any other screen.
     */
    function syncWorkspace() {
        const active = document.querySelector('.tab-pane.active');
        document.body.dataset.workspace = active ? active.id.replace(/^tab-/, '') : 'cockpit';
    }

    /**
     * Mirror the active route into the breadcrumb.
     */
    function syncBreadcrumb() {
        const current = document.getElementById('breadcrumb-current');
        const eyebrow = document.getElementById('page-eyebrow');
        const active = document.querySelector('.nav-item.active');
        const title = (active && active.textContent ? active.textContent : '').trim();
        if (current && title) current.textContent = title;
        if (eyebrow) {
            const group = active ? active.closest('.nav-group') : null;
            const label = group ? group.querySelector('.nav-group-label') : null;
            eyebrow.textContent = (label && label.textContent ? label.textContent : 'Studio').trim();
        }
    }

    /**
     * Add tooltips to rail icons and wire the drawer toggle.
     */
    function decorateNav() {
        document.querySelectorAll('.nav-item').forEach((item) => {
            const label = (item.textContent || '').trim();
            if (label) item.title = label;
            item.addEventListener('click', closeDrawer);
        });

        const drawerButton = document.getElementById('btn-nav-drawer');
        const layout = document.querySelector('.app-layout');
        if (drawerButton && layout) {
            drawerButton.addEventListener('click', () => {
                const open = layout.classList.toggle('nav-open');
                drawerButton.setAttribute('aria-expanded', open ? 'true' : 'false');
            });
            layout.addEventListener('click', (event) => {
                if (!layout.classList.contains('nav-open')) return;
                if (event.target.closest('.sidebar') || event.target.closest('#btn-nav-drawer')) return;
                closeDrawer();
            });
        }
    }

    /**
     * Global keyboard map: palette, rail, help and g-prefixed jumps.
     */
    function bindShortcuts() {
        let gPressed = false;
        let gTimer = 0;
        const jumps = {
            c: '/chat',
            s: '/studio',
            a: '/audio',
            v: '/vision',
            k: '/cockpit',
            o: '/models/ollama',
            h: '/models/hub',
            b: '/benchmarks',
            e: '/embeddings'
        };

        document.addEventListener('keydown', (event) => {
            const { input } = paletteNodes();
            const target = event.target;
            const typing = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable);
            const meta = event.ctrlKey || event.metaKey;

            if (meta && event.key.toLowerCase() === 'k') {
                event.preventDefault();
                paletteState.open ? closePalette() : openPalette();
                return;
            }

            if (paletteState.open) {
                if (event.key === 'Escape') {
                    event.preventDefault();
                    closePalette();
                } else if (event.key === 'ArrowDown') {
                    event.preventDefault();
                    paletteState.index = Math.min(paletteState.index + 1, paletteState.items.length - 1);
                    highlight();
                } else if (event.key === 'ArrowUp') {
                    event.preventDefault();
                    paletteState.index = Math.max(paletteState.index - 1, 0);
                    highlight();
                } else if (event.key === 'Enter') {
                    event.preventDefault();
                    const cmd = paletteState.items[paletteState.index];
                    if (cmd) runCommand(cmd);
                } else if (event.key === 'Tab') {
                    event.preventDefault();
                }
                return;
            }

            if (meta && event.key.toLowerCase() === 'b') {
                event.preventDefault();
                toggleRail();
                return;
            }

            if (typing) return;

            if (event.key === 'Escape') {
                closeDrawer();
                return;
            }

            if (event.key === '?') {
                event.preventDefault();
                toast('Ctrl K commands  |  Ctrl B sidebar  |  g then c/s/a/v/k/o/h/b/e jumps', { tone: 'info', timeout: 7000 });
                return;
            }

            const key = event.key.toLowerCase();
            if (gPressed && jumps[key]) {
                event.preventDefault();
                gPressed = false;
                window.location.assign(jumps[key]);
                return;
            }
            if (key === 'g') {
                gPressed = true;
                window.clearTimeout(gTimer);
                gTimer = window.setTimeout(() => { gPressed = false; }, 1200);
            }
            if (input && document.activeElement === input) return;
        });
    }

    /**
     * Wire the theme picker: choose a palette, persist it, keep ARIA honest.
     *
     * The chosen name is stored under `arc-runner-theme` and re-applied before
     * first paint by the inline script in the document head.
     */
    function initThemePicker() {
        const button = document.getElementById('theme-picker');
        const menu = document.getElementById('theme-menu');
        if (!button || !menu) return;
        const options = [...menu.querySelectorAll('[data-theme-choice]')];

        const apply = (theme) => {
            document.documentElement.setAttribute('data-theme', theme);
            options.forEach((option) => {
                option.setAttribute('aria-checked', option.dataset.themeChoice === theme ? 'true' : 'false');
            });
            writePref('theme', theme);
            try {
                window.localStorage.setItem('arc-runner-theme', theme);
            } catch (_) {
                /* Storage blocked: the palette still applies for this session. */
            }
        };

        const current = document.documentElement.getAttribute('data-theme') || 'arc';
        options.forEach((option) => {
            option.setAttribute('aria-checked', option.dataset.themeChoice === current ? 'true' : 'false');
            option.addEventListener('click', () => {
                apply(option.dataset.themeChoice);
                menu.hidden = true;
                button.setAttribute('aria-expanded', 'false');
                button.focus();
            });
        });

        button.addEventListener('click', () => {
            const open = menu.hidden;
            menu.hidden = !open;
            button.setAttribute('aria-expanded', open ? 'true' : 'false');
            if (open) {
                const selected = options.find((option) => option.getAttribute('aria-checked') === 'true');
                if (selected) selected.focus();
            }
        });

        document.addEventListener('click', (event) => {
            if (menu.hidden) return;
            if (event.target.closest('#theme-picker') || event.target.closest('#theme-menu')) return;
            menu.hidden = true;
            button.setAttribute('aria-expanded', 'false');
        });

        menu.addEventListener('keydown', (event) => {
            if (event.key !== 'Escape') return;
            menu.hidden = true;
            button.setAttribute('aria-expanded', 'false');
            button.focus();
        });
    }

    /**
     * Bootstrap the shell once the document is parsed.
     */
    function initShell() {
        initThemePicker();
        document.querySelectorAll('[data-palette-open], #btn-command-palette').forEach((button) => {
            button.addEventListener('click', openPalette);
        });

        const { root, input } = paletteNodes();
        if (root) {
            root.addEventListener('mousedown', (event) => {
                if (event.target === root) closePalette();
            });
        }
        if (input) {
            input.addEventListener('input', () => {
                paletteState.index = 0;
                renderPalette();
            });
        }

        const layout = document.querySelector('.app-layout');
        if (layout) {
            if (readPrefs().collapsed) layout.classList.add('sidebar-collapsed');
            new MutationObserver(syncRailState).observe(layout, { attributes: true, attributeFilter: ['class'] });
        }
        syncRailState();

        decorateNav();
        syncWorkspace();
        syncBreadcrumb();
        document.querySelectorAll('.tab-pane').forEach((pane) => {
            new MutationObserver(syncWorkspace).observe(pane, { attributes: true, attributeFilter: ['class'] });
        });
        bindShortcuts();
        writePref('lastScreen', window.location.pathname);

        const title = document.getElementById('page-title');
        if (title) {
            new MutationObserver(syncBreadcrumb).observe(title, { childList: true, characterData: true, subtree: true });
        }

        document.addEventListener('click', (event) => {
            const link = event.target.closest('a.nav-item');
            if (link) writePref('lastScreen', link.getAttribute('href'));
        });

        window.arcToast = toast;

        // Native alert() dialogs block the tab and look nothing like the studio.
        // Route every existing call through the toast stack, keeping the tone
        // readable from the message itself.
        window.alert = function (message) {
            const text = String(message);
            let tone = 'info';
            if (/error|failed|invalid|cannot|no local|please /i.test(text)) tone = 'error';
            else if (/complete|success/i.test(text)) tone = 'success';
            toast(text, { tone: tone, timeout: 7000 });
        };
    }

    window.arcShell = { toast, openPalette, closePalette, toggleRail };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initShell);
    } else {
        initShell();
    }
})();
