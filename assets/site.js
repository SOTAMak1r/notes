/* shared site interactions: cursor glow, scroll progress, nav hide,
   back-to-top, reveal-on-scroll. (Mirrors sotamak1r.github.io.) */

// ---------- scroll reveal ----------
(function() {
    var io = new IntersectionObserver(function(entries) {
        entries.forEach(function(en) {
            if (en.isIntersecting) {
                en.target.classList.add('in');
                io.unobserve(en.target);
            }
        });
    }, { threshold: 0.08, rootMargin: '0px 0px -40px 0px' });
    document.querySelectorAll('.reveal').forEach(function(el) { io.observe(el); });
})();

// ---------- cursor glow ----------
(function() {
    var glow = document.getElementById('cursorGlow');
    if (glow && window.matchMedia('(hover: hover)').matches) {
        window.addEventListener('mousemove', function(e) {
            glow.classList.add('on');
            glow.style.left = e.clientX + 'px';
            glow.style.top  = e.clientY + 'px';
        });
        window.addEventListener('mouseleave', function() { glow.classList.remove('on'); });
    }
})();

// ---------- card spotlight follow (note cards) ----------
(function() {
    document.querySelectorAll('.note-card').forEach(function(card) {
        card.addEventListener('mousemove', function(e) {
            var r = card.getBoundingClientRect();
            var x = ((e.clientX - r.left) / r.width) * 100;
            var y = ((e.clientY - r.top) / r.height) * 100;
            card.style.setProperty('--mx', x + '%');
            card.style.setProperty('--my', y + '%');
        });
    });
    // Re-bind after dynamic injection (notes index renders cards async)
    var mo = new MutationObserver(function() {
        document.querySelectorAll('.note-card').forEach(function(card) {
            if (card.__bound) return;
            card.__bound = true;
            card.addEventListener('mousemove', function(e) {
                var r = card.getBoundingClientRect();
                var x = ((e.clientX - r.left) / r.width) * 100;
                var y = ((e.clientY - r.top) / r.height) * 100;
                card.style.setProperty('--mx', x + '%');
                card.style.setProperty('--my', y + '%');
            });
        });
    });
    var grid = document.getElementById('noteGrid');
    if (grid) mo.observe(grid, { childList: true });
})();

// ---------- smooth anchor ----------
document.querySelectorAll('a[href^="#"]').forEach(function(anchor) {
    anchor.addEventListener('click', function (e) {
        var href = this.getAttribute('href');
        if (href.length > 1 && document.querySelector(href)) {
            e.preventDefault();
            document.querySelector(href).scrollIntoView({ behavior: 'smooth' });
        }
    });
});

// ---------- scroll progress + nav hide + back to top ----------
(function() {
    var prog   = document.getElementById('scrollProgress');
    var topnav = document.getElementById('topnav');
    var totop  = document.getElementById('totop');
    var lastY  = 0;
    function onScroll() {
        var h = document.documentElement;
        var scrolled = (h.scrollTop) / (h.scrollHeight - h.clientHeight);
        if (prog) prog.style.width = (Math.max(0, Math.min(1, scrolled)) * 100) + '%';
        var y = window.scrollY;
        if (topnav) {
            if (y > 240 && y > lastY) topnav.classList.add('hidden');
            else topnav.classList.remove('hidden');
        }
        if (totop) {
            if (y > 600) totop.classList.add('show');
            else totop.classList.remove('show');
        }
        lastY = y;
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    if (totop) {
        totop.addEventListener('click', function() {
            window.scrollTo({ top: 0, behavior: 'smooth' });
        });
    }
})();
