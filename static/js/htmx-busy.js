// While an htmx button's POST/PUT/PATCH/DELETE is in flight, disable it and show a
// spinner, so a slow request (send back for changes, approve, reject, ...) can't
// be fired twice and the user can see it was received.
(function () {
    var style = document.createElement('style');
    style.textContent =
        'button.htmx-busy{cursor:progress;opacity:.75}' +
        'button.htmx-busy::after{content:"";display:inline-block;width:.85em;height:.85em;margin-left:.45em;' +
        'vertical-align:-.12em;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;' +
        'animation:htmx-busy-spin .6s linear infinite}' +
        '@keyframes htmx-busy-spin{to{transform:rotate(360deg)}}' +
        '@media (prefers-reduced-motion:reduce){button.htmx-busy::after{animation:none;border-right-color:currentColor;opacity:.5}}';
    document.head.appendChild(style);

    document.addEventListener('htmx:beforeRequest', function (e) {
        var elt = e.detail.elt;
        if (!elt || elt.tagName !== 'BUTTON' || e.detail.requestConfig.verb === 'get') return;
        elt.dataset.htmxBusyWasDisabled = elt.disabled ? '1' : '';
        elt.disabled = true;
        elt.classList.add('htmx-busy');
        elt.setAttribute('aria-busy', 'true');
    });

    document.addEventListener('htmx:afterRequest', function (e) {
        var elt = e.detail.elt;
        if (!elt || !elt.classList || !elt.classList.contains('htmx-busy')) return;
        elt.disabled = elt.dataset.htmxBusyWasDisabled === '1';
        delete elt.dataset.htmxBusyWasDisabled;
        elt.classList.remove('htmx-busy');
        elt.removeAttribute('aria-busy');
    });
})();
