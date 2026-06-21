(function () {
    var html = document.documentElement;
    var icon = document.getElementById('theme-icon');
    var stored = localStorage.getItem('eeg-theme') || 'dark';
    html.setAttribute('data-theme', stored);
    updateIcon(stored);

    document.getElementById('theme-toggle').addEventListener('click', function () {
        var next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
        html.setAttribute('data-theme', next);
        localStorage.setItem('eeg-theme', next);
        updateIcon(next);
    });

    function updateIcon(theme) {
        if (!icon) return;
        if (theme === 'dark') {
            icon.innerHTML = '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';
        } else {
            icon.innerHTML = '<circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/>';
        }
    }
})();
