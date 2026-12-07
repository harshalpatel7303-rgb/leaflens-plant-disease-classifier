/* LeafLens — progressive enhancement only.
   The form still posts to the server exactly as before; this file adds
   smooth scrolling, drag-and-drop, a local preview, a busy state and reveals. */
(function () {
  'use strict';

  var doc = document.documentElement;
  var body = document.body;
  var reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  var finePointer = window.matchMedia('(pointer: fine)');

  function headerOffset() {
    var head = document.querySelector('.site-head');
    return (head ? head.offsetHeight : 0) + 20;
  }

  /* ---------- smooth scroll (wheel easing + anchor glides) ---------- */
  var target = window.scrollY;
  var current = window.scrollY;
  var frame = null;
  var ease = 0.1;

  function maxScroll() {
    return Math.max(0, doc.scrollHeight - window.innerHeight);
  }

  function step() {
    current += (target - current) * ease;
    if (Math.abs(target - current) < 0.5) current = target;
    window.scrollTo(0, current);
    frame = current === target ? null : requestAnimationFrame(step);
  }

  function glideTo(y, speed) {
    target = Math.min(Math.max(y, 0), maxScroll());
    if (reduceMotion.matches) {
      current = target;
      window.scrollTo(0, target);
      return;
    }
    ease = speed || 0.1;
    if (!frame) {
      current = window.scrollY;
      frame = requestAnimationFrame(step);
    }
  }

  function scrollableParent(el) {
    while (el && el !== body && el !== doc) {
      var style = getComputedStyle(el);
      if (/(auto|scroll)/.test(style.overflowY) && el.scrollHeight > el.clientHeight) return el;
      el = el.parentElement;
    }
    return null;
  }

  window.addEventListener('wheel', function (event) {
    if (reduceMotion.matches || !finePointer.matches) return;
    if (event.ctrlKey || event.defaultPrevented || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return;
    if (scrollableParent(event.target)) return;
    var unit = event.deltaMode === 1 ? 32 : event.deltaMode === 2 ? window.innerHeight : 1;
    event.preventDefault();
    if (!frame) target = current = window.scrollY;
    glideTo(target + event.deltaY * unit, 0.1);
  }, { passive: false });

  window.addEventListener('scroll', function () {
    if (!frame) target = current = window.scrollY;
    body.classList.toggle('is-scrolled', window.scrollY > 8);
  }, { passive: true });

  // keyboard, scrollbar and touch take over cleanly
  ['keydown', 'mousedown', 'touchstart'].forEach(function (type) {
    window.addEventListener(type, function () {
      if (frame) { cancelAnimationFrame(frame); frame = null; }
    }, { passive: true });
  });

  document.querySelectorAll('a[data-scroll]').forEach(function (link) {
    link.addEventListener('click', function (event) {
      var id = link.getAttribute('href');
      var el = id === '#top' ? doc : document.querySelector(id);
      if (!el) return;
      event.preventDefault();
      var y = el === doc ? 0 : el.getBoundingClientRect().top + window.scrollY - headerOffset() + 20;
      if (!frame) target = current = window.scrollY;
      glideTo(y, 0.075);
      if (history.replaceState) history.replaceState(null, '', id === '#top' ? location.pathname : id);
    });
  });

  /* ---------- reveal on scroll ---------- */
  var reveals = document.querySelectorAll('[data-reveal]');
  document.querySelectorAll('.plate-list [data-reveal]').forEach(function (el, i) {
    el.style.setProperty('--i', i);
    el.querySelectorAll('.marks > *').forEach(function (mark, j) { mark.style.setProperty('--j', j); });
  });
  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-in');
          io.unobserve(entry.target);
        }
      });
    }, { rootMargin: '0px 0px -12% 0px', threshold: 0.12 });
    reveals.forEach(function (el) { io.observe(el); });
  } else {
    reveals.forEach(function (el) { el.classList.add('is-in'); });
  }

  /* ---------- upload: drop, preview, busy ---------- */
  var form = document.querySelector('[data-intake]');
  var mount = document.querySelector('[data-drop]');
  var input = document.getElementById('image');
  var chosen = mount && mount.querySelector('.mount-chosen');
  var empty = mount && mount.querySelector('.mount-empty');
  var chosenImg = mount && mount.querySelector('[data-chosen-img]');
  var chosenName = mount && mount.querySelector('[data-chosen-name]');
  var submit = document.querySelector('[data-submit]');
  var objectUrl = null;

  if (form && mount && input) {
    if ('draggable' in mount && finePointer.matches) body.classList.add('can-drop');

    var showChoice = function () {
      var file = input.files && input.files[0];
      if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
      if (!file) {
        chosen.hidden = true;
        empty.hidden = false;
        return;
      }
      chosenName.textContent = file.name;
      if (/^image\/(jpeg|png|webp)$/.test(file.type)) {
        objectUrl = URL.createObjectURL(file);
        chosenImg.src = objectUrl;
        chosenImg.alt = 'Selected photograph: ' + file.name;
        chosenImg.hidden = false;
      } else {
        chosenImg.removeAttribute('src');
        chosenImg.hidden = true;
      }
      chosen.hidden = false;
      empty.hidden = true;
    };

    input.addEventListener('change', showChoice);
    if (input.files && input.files.length) showChoice();

    var depth = 0;
    mount.addEventListener('dragenter', function (event) {
      event.preventDefault();
      depth += 1;
      mount.classList.add('is-over');
    });
    mount.addEventListener('dragover', function (event) {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = 'copy';
    });
    mount.addEventListener('dragleave', function () {
      depth = Math.max(0, depth - 1);
      if (!depth) mount.classList.remove('is-over');
    });
    mount.addEventListener('drop', function (event) {
      event.preventDefault();
      depth = 0;
      mount.classList.remove('is-over');
      var files = event.dataTransfer && event.dataTransfer.files;
      if (!files || !files.length) return;
      try {
        var transfer = new DataTransfer();
        transfer.items.add(files[0]);
        input.files = transfer.files;
      } catch (err) {
        input.files = files;
      }
      input.dispatchEvent(new Event('change', { bubbles: true }));
    });
    // stop a missed drop from navigating away from the page
    window.addEventListener('dragover', function (event) { event.preventDefault(); });
    window.addEventListener('drop', function (event) { event.preventDefault(); });

    form.addEventListener('submit', function () {
      if (!input.files || !input.files.length) return;
      submit.classList.add('is-busy');
      submit.setAttribute('aria-busy', 'true');
      submit.querySelector('.analyse-label').textContent = 'Analysing leaf…';
      // disable after the browser has captured the submission
      setTimeout(function () { submit.disabled = true; }, 0);
    });

    // coming back via the back button restores a usable form
    window.addEventListener('pageshow', function (event) {
      if (!event.persisted) return;
      submit.classList.remove('is-busy');
      submit.removeAttribute('aria-busy');
      submit.disabled = false;
      submit.querySelector('.analyse-label').textContent = 'Analyse leaf';
    });
  }

  /* ---------- result: count up, bring into view ---------- */
  var num = document.querySelector('.confidence .num[data-count]');
  if (num && !reduceMotion.matches) {
    var end = parseFloat(num.getAttribute('data-count'));
    var start = null;
    var duration = 1400;
    var delay = 850;
    num.textContent = '0.00%';
    var tick = function (now) {
      if (start === null) start = now + delay;
      var t = Math.min(Math.max((now - start) / duration, 0), 1);
      var eased = 1 - Math.pow(2, -10 * t);
      num.textContent = (t === 1 ? end : end * eased).toFixed(2) + '%';
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  // on narrow screens the result sits under the form: glide to it after upload
  if ((body.classList.contains('has-result') || body.classList.contains('has-error')) && window.innerWidth <= 900) {
    var focusEl = body.classList.contains('has-result') ? document.getElementById('result') : document.querySelector('.error');
    if (focusEl) {
      setTimeout(function () {
        glideTo(focusEl.getBoundingClientRect().top + window.scrollY - headerOffset(), 0.07);
      }, 350);
    }
  }
})();
