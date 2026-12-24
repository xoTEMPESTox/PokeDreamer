// ============================================================
// PokéDreamer Docs — main.js
// Motion runs on GSAP + ScrollTrigger, WebGL on OGL (assets/vendor/).
// Everything here is progressive: without WebGL the colour field is a
// CSS gradient and the hero screen is a still; with reduced motion all
// content is visible and nothing plays by itself.
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
  const root = document.documentElement;
  const gsap = window.gsap;
  const ScrollTrigger = window.ScrollTrigger;
  const OGL = window.OGL;
  const mqReduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  const finePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
  const smallScreen = window.matchMedia('(max-width: 720px)').matches;
  const motion = !!gsap && !!ScrollTrigger && !mqReduce.matches;
  if (gsap && ScrollTrigger) gsap.registerPlugin(ScrollTrigger);
  if (!motion) root.classList.remove('motion');

  const hasWebGL = (() => {
    try {
      const c = document.createElement('canvas');
      return !!(c.getContext('webgl2') || c.getContext('webgl'));
    } catch (e) { return false; }
  })();
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const themeListeners = [];

  // ── Navbar ──────────────────────────────────────────────────
  const navbar = document.getElementById('navbar');
  if (navbar) {
    const onScroll = () => navbar.classList.toggle('scrolled', window.scrollY > 30);
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }
  const toggle = document.getElementById('navToggle');
  const navLinks = document.getElementById('navLinks');
  if (toggle && navLinks) {
    const setOpen = open => {
      navLinks.classList.toggle('open', open);
      toggle.setAttribute('aria-expanded', String(open));
    };
    setOpen(false);
    toggle.addEventListener('click', () => setOpen(!navLinks.classList.contains('open')));
    navLinks.querySelectorAll('.nav-link').forEach(link => link.addEventListener('click', () => setOpen(false)));
    document.addEventListener('keydown', e => { if (e.key === 'Escape') setOpen(false); });
  }

  // ── Theme toggle ────────────────────────────────────────────
  const themeToggle = document.getElementById('themeToggle');
  if (themeToggle) {
    themeToggle.addEventListener('click', () => {
      const newTheme = root.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
      root.setAttribute('data-theme', newTheme);
      localStorage.setItem('theme', newTheme);
      themeListeners.forEach(fn => fn());
    });
  }

  // ── Active sidebar link tracking ────────────────────────────
  const sidebarLinks = document.querySelectorAll('.sidebar-link[href^="#"]');
  if (sidebarLinks.length > 0) {
    const sidebar = document.querySelector('.docs-sidebar');
    const headings = Array.from(document.querySelectorAll('.prose h2, .prose h3, .prose .api-class')).filter(h => h.id && Array.from(sidebarLinks).some(l => l.getAttribute('href') === `#${h.id}`));
    // the current section is the last heading that has passed under the navbar
    let current = null, spyQueued = false;
    const spy = () => {
      spyQueued = false;
      let id = null;
      headings.forEach(h => { if (h.getBoundingClientRect().top <= 140) id = h.id; });
      if (!id || id === current) return;
      current = id;
      sidebarLinks.forEach(link => {
        const on = link.getAttribute('href') === `#${id}`;
        link.classList.toggle('active', on);
        // on phones the sidebar is a sideways strip: keep the active pill in view
        if (on && sidebar && sidebar.scrollWidth > sidebar.clientWidth) {
          sidebar.scrollTo({ left: link.offsetLeft - sidebar.clientWidth / 2 + link.offsetWidth / 2, behavior: mqReduce.matches ? 'auto' : 'smooth' });
        }
      });
    };
    window.addEventListener('scroll', () => { if (!spyQueued) { spyQueued = true; requestAnimationFrame(spy); } }, { passive: true });
    spy();
  }

  // ── Copy code buttons ───────────────────────────────────────
  window.copyCode = function(btn) {
    const pre = btn.closest('.code-block').querySelector('pre');
    if (!pre) return;
    const done = () => {
      btn.textContent = 'Copied!';
      btn.classList.add('copied');
      setTimeout(() => {
        btn.textContent = 'Copy';
        btn.classList.remove('copied');
      }, 2000);
    };
    navigator.clipboard.writeText(pre.textContent.trim()).then(done).catch(() => {
      // Fallback for older browsers
      const textarea = document.createElement('textarea');
      textarea.value = pre.textContent.trim();
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand('copy');
      document.body.removeChild(textarea);
      done();
    });
  };

  // ── Videos: play only while visible; never by themselves under reduced motion ──
  const loopVideos = Array.from(document.querySelectorAll('video[data-autoplay]'));
  if (loopVideos.length) {
    const visible = new Set();
    const sync = v => {
      if (visible.has(v) && !mqReduce.matches && !document.hidden) v.play().catch(() => {});
      else v.pause();
    };
    const io = new IntersectionObserver(entries => {
      entries.forEach(e => {
        if (e.isIntersecting) visible.add(e.target); else visible.delete(e.target);
        sync(e.target);
      });
    }, { threshold: 0.35 });
    const applyMotionPref = () => loopVideos.forEach(v => {
      v.controls = mqReduce.matches;   // with reduced motion the visitor starts them by hand
      sync(v);
    });
    loopVideos.forEach(v => io.observe(v));
    applyMotionPref();
    mqReduce.addEventListener('change', applyMotionPref);
    document.addEventListener('visibilitychange', () => loopVideos.forEach(sync));
  }

  // ── Showcase chapters ───────────────────────────────────────
  const showcase = document.getElementById('showcaseVideo');
  window.seekShowcase = function(time, e) {
    if (e) e.preventDefault();
    if (!showcase) return;
    showcase.currentTime = time;
    showcase.play();
    showcase.scrollIntoView({ behavior: mqReduce.matches ? 'auto' : 'smooth', block: 'center' });
  };
  if (showcase) {
    const chapters = Array.from(document.querySelectorAll('.showcase-chapters a[href^="#t="]'))
      .map(a => ({ a, t: parseFloat(a.getAttribute('href').slice(3)) }));
    showcase.addEventListener('timeupdate', () => {
      let current = null;
      chapters.forEach(c => { if (showcase.currentTime >= c.t - 0.05) current = c; });
      chapters.forEach(c => c.a.classList.toggle('is-current', c === current && showcase.currentTime > 0));
    });
  }

  // ── Colour field: slow dithered WebGL field behind the page openings ──
  // Colours come from the --field-* custom properties. Rendered at 1/3 resolution
  // (one fragment per dither cell), 30 fps, paused off screen and in hidden tabs.
  const hexToRgb = hex => {
    const h = hex.trim().replace('#', '');
    const n = parseInt(h.length === 3 ? h.split('').map(c => c + c).join('') : h, 16);
    return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255];
  };
  const TRI_VERT = 'attribute vec2 uv; attribute vec2 position; varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position, 0., 1.); }';
  const FIELD_FRAG = `
    precision highp float;
    uniform float uTime, uAmt;
    uniform vec2 uRes, uMouse;
    uniform vec3 uBg, uC1, uC2, uC3;
    float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
    float noise(vec2 p){
      vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
      return mix(mix(hash(i), hash(i + vec2(1., 0.)), f.x), mix(hash(i + vec2(0., 1.)), hash(i + vec2(1., 1.)), f.x), f.y);
    }
    float fbm(vec2 p){ float v = 0., a = .5; for (int i = 0; i < 4; i++){ v += a * noise(p); p = p * 2.03 + vec2(11.3, 7.1); a *= .5; } return v; }
    float bayer2(vec2 a){ a = floor(a); return fract(a.x / 2. + a.y * a.y * .75); }
    float bayer4(vec2 a){ return bayer2(.5 * a) * .25 + bayer2(a); }
    void main(){
      vec2 uv = gl_FragCoord.xy / uRes;
      float asp = uRes.x / uRes.y;
      vec2 p = vec2(uv.x * asp, uv.y) * 1.3;
      vec2 m = vec2(uMouse.x * asp, uMouse.y) * 1.3;
      float md = length(p - m);
      p -= (p - m) * .12 * exp(-md * md * 3.);
      float t = uTime * .03;
      float n1 = fbm(p + vec2(t, -t * .7));
      float n2 = fbm(p * 1.6 + vec2(-t * .6, t * .4) + n1 * 1.2);
      vec3 col = mix(uC1, uC2, smoothstep(.3, .7, n1));
      col = mix(col, uC3, smoothstep(.56, .8, fbm(p * .9 - vec2(t * .5, 0.) + 3.7)) * .8);
      float inten = smoothstep(.3, .84, n2) + .2 * exp(-md * md * 5.);
      float q = clamp(floor(inten * 4. + bayer4(gl_FragCoord.xy)) / 4., 0., 1.);
      gl_FragColor = vec4(mix(uBg, col, q * uAmt), 1.);
    }`;

  function initField(host) {
    const canvas = document.createElement('canvas');
    canvas.className = 'field';
    canvas.setAttribute('aria-hidden', 'true');
    let renderer;
    try {
      renderer = new OGL.Renderer({ canvas, dpr: 1, alpha: false, antialias: false, depth: false, powerPreference: 'low-power' });
    } catch (e) { return; }
    const gl = renderer.gl;
    const program = new OGL.Program(gl, {
      vertex: TRI_VERT,
      fragment: FIELD_FRAG,
      uniforms: {
        uTime: { value: 0 }, uAmt: { value: 0.5 }, uRes: { value: [1, 1] }, uMouse: { value: [0.7, 0.6] },
        uBg: { value: [0, 0, 0] }, uC1: { value: [0, 0, 0] }, uC2: { value: [0, 0, 0] }, uC3: { value: [0, 0, 0] },
      },
    });
    const mesh = new OGL.Mesh(gl, { geometry: new OGL.Triangle(gl), program });
    const u = program.uniforms;
    const cell = smallScreen ? 4 : 3;   // CSS px per dither cell
    const mouse = { x: 0.7, y: 0.6 };
    let onScreen = true, last = 0, rect = host.getBoundingClientRect();

    const render = () => {
      u.uMouse.value = [mouse.x, mouse.y];
      renderer.render({ scene: mesh });
    };
    const palette = () => {
      const cs = getComputedStyle(root);
      u.uBg.value = hexToRgb(cs.getPropertyValue('--field-bg'));
      u.uC1.value = hexToRgb(cs.getPropertyValue('--field-1'));
      u.uC2.value = hexToRgb(cs.getPropertyValue('--field-2'));
      u.uC3.value = hexToRgb(cs.getPropertyValue('--field-3'));
      u.uAmt.value = parseFloat(cs.getPropertyValue('--field-amount')) || 0.5;
      render();
    };
    const resize = () => {
      rect = host.getBoundingClientRect();
      const w = Math.max(2, Math.round(rect.width / cell)), h = Math.max(2, Math.round(rect.height / cell));
      renderer.setSize(w, h);
      canvas.style.width = canvas.style.height = '';   // CSS stretches it; image-rendering keeps the cells crisp
      u.uRes.value = [w, h];
      render();
    };
    host.prepend(canvas);
    u.uTime.value = 40;
    resize();
    palette();
    canvas.classList.add('is-live');
    themeListeners.push(palette);
    new ResizeObserver(resize).observe(host);
    if (!motion) return;   // reduced motion: one still frame

    new IntersectionObserver(es => { onScreen = es[0].isIntersecting; }).observe(host);
    if (finePointer) {
      const toX = gsap.quickTo(mouse, 'x', { duration: 1.4, ease: 'power3' });
      const toY = gsap.quickTo(mouse, 'y', { duration: 1.4, ease: 'power3' });
      window.addEventListener('pointermove', e => {
        if (!onScreen) return;
        rect = host.getBoundingClientRect();
        toX(clamp((e.clientX - rect.left) / rect.width, 0, 1));
        toY(clamp(1 - (e.clientY - rect.top) / rect.height, 0, 1));
      }, { passive: true });
    }
    gsap.ticker.add(time => {
      if (!onScreen || document.hidden || time - last < 1 / 30) return;
      last = time;
      u.uTime.value = 40 + time;
      render();
    });
  }
  if (OGL && hasWebGL && gsap) document.querySelectorAll('[data-field]').forEach(initField);

  // ── Dream screen (home hero) ────────────────────────────────
  // The divider compares the real game (left) with the world model's dream (right).
  const DREAM_FRAG = `
    precision highp float;
    uniform sampler2D tMap;
    uniform float uSplit;
    varying vec2 vUv;
    void main(){
      float dream = step(uSplit, vUv.x);
      // the video is [real 640 | gap 24 | dream 640] = 1304 px wide
      float x = mix(vUv.x * 640. / 1304., (664. + vUv.x * 640.) / 1304., dream);
      gl_FragColor = vec4(texture2D(tMap, vec2(x, vUv.y)).rgb, 1.);
    }`;

  function initDream(el) {
    const screen = el.querySelector('.dream-screen');
    const range = el.querySelector('.dream-range');
    const status = el.querySelector('.dream-status');
    const video = el.querySelector('.dream-video');
    const canvas = el.querySelector('.dream-gl');
    const bezel = el.querySelector('.dream-bezel');
    const state = { split: 0.5 };
    const say = text => { if (status) status.textContent = text; };
    const setSplit = v => {
      state.split = clamp(v, 0, 1);
      screen.style.setProperty('--split', (state.split * 100).toFixed(2) + '%');
      range.value = Math.round(state.split * 100);
    };
    setSplit(0.5);

    // divider: drag anywhere on the screen, or use the arrow keys on the (visually hidden) range input
    let dragging = false, rect = null;
    const fromEvent = e => setSplit((e.clientX - rect.left) / rect.width);
    screen.addEventListener('pointerdown', e => {
      if (e.button) return;
      dragging = true;
      rect = screen.getBoundingClientRect();
      screen.setPointerCapture(e.pointerId);
      if (gsap) gsap.killTweensOf(state, 'split');
      fromEvent(e);
    });
    screen.addEventListener('pointermove', e => { if (dragging) fromEvent(e); });
    const endDrag = () => { dragging = false; };
    screen.addEventListener('pointerup', endDrag);
    screen.addEventListener('pointercancel', endDrag);
    range.addEventListener('input', () => {
      if (gsap) gsap.killTweensOf(state, 'split');
      setSplit(range.value / 100);
    });

    if (!motion) {   // reduced motion or no GSAP: the still comparison, fully usable
      say('real game | dream');
      return;
    }

    // intro: the copy rises in, the screen opens on the dream, then the divider sweeps to the middle
    const intro = gsap.utils.toArray('.hero [data-intro]');
    const chips = el.querySelectorAll('.dream-chip, .dream-divider');
    const tl = gsap.timeline({ defaults: { ease: 'power3.out' } });
    tl.to(intro, { opacity: 1, y: 0, duration: 0.8, stagger: 0.08, startAt: { y: 18 } }, 0.05);

    if (OGL && hasWebGL) {
      try { startGL(); } catch (e) { /* the CSS layers under the canvas show the still comparison */ }
    }
    setSplit(0);
    tl.to(state, { split: 0.5, duration: 1.3, ease: 'power3.inOut', onUpdate: () => setSplit(state.split) }, 0.7);
    tl.to(chips, { opacity: 1, duration: 0.5, stagger: 0.08 }, '<0.5');

    function startGL() {
      const renderer = new OGL.Renderer({ canvas, dpr: Math.min(window.devicePixelRatio || 1, 2), alpha: false, antialias: false, depth: false });
      const g = renderer.gl;
      const texture = new OGL.Texture(g, { generateMipmaps: false, minFilter: g.LINEAR, magFilter: g.LINEAR });
      const program = new OGL.Program(g, {
        vertex: TRI_VERT,
        fragment: DREAM_FRAG,
        uniforms: {
          tMap: { value: texture }, uSplit: { value: 0.5 },
        },
      });
      const mesh = new OGL.Mesh(g, { geometry: new OGL.Triangle(g), program });
      const u = program.uniforms;
      const resize = () => {
        renderer.setSize(screen.clientWidth, screen.clientHeight);
        canvas.style.width = canvas.style.height = '';
      };
      resize();
      new ResizeObserver(resize).observe(screen);

      // start from the poster, switch to the video once it plays
      let source = null;
      const poster = new Image();
      poster.onload = () => { if (!source) { source = poster; texture.image = poster; } canvas.classList.add('is-live'); };
      poster.src = video.getAttribute('poster');
      video.addEventListener('playing', () => { source = video; texture.image = video; }, { once: true });

      let onScreen = true;
      new IntersectionObserver(es => {
        onScreen = es[0].isIntersecting;
        if (onScreen && !document.hidden) video.play().catch(() => {}); else video.pause();
      }, { threshold: 0.1 }).observe(screen);
      document.addEventListener('visibilitychange', () => {
        if (onScreen && !document.hidden) video.play().catch(() => {}); else video.pause();
      });

      gsap.ticker.add(() => {
        if (!onScreen || document.hidden || !source) return;
        if (source === video && video.readyState >= 2) texture.needsUpdate = true;
        u.uSplit.value = state.split;
        renderer.render({ scene: mesh });
      });
      return g;
    }

    // slight tilt of the whole device toward the cursor
    if (finePointer && bezel) {
      gsap.set(bezel, { transformPerspective: 1200 });
      const rx = gsap.quickTo(bezel, 'rotationX', { duration: 0.6, ease: 'power3' });
      const ry = gsap.quickTo(bezel, 'rotationY', { duration: 0.6, ease: 'power3' });
      el.addEventListener('pointermove', e => {
        const r = el.getBoundingClientRect();
        ry(((e.clientX - r.left) / r.width - 0.5) * 5);
        rx(-((e.clientY - r.top) / r.height - 0.5) * 4);
      });
      el.addEventListener('pointerleave', () => { rx(0); ry(0); });
    }
  }
  const dreamEl = document.getElementById('dream');
  if (dreamEl) initDream(dreamEl);

  // inner pages: the opening lines rise in
  if (motion && !dreamEl) {
    gsap.to('[data-intro]', { opacity: 1, y: 0, duration: 0.8, stagger: 0.09, ease: 'power3.out', startAt: { y: 18 }, delay: 0.05 });
  }

  // ── Figures: wrap the media (tilt target) ──
  document.querySelectorAll('figure.glass-card').forEach(fig => {
    const media = Array.from(fig.children).filter(n => n.matches('img, video'));
    if (!media.length) return;
    const wrap = document.createElement('div');
    wrap.className = 'media';
    fig.insertBefore(wrap, media[0]);
    media.forEach(m => wrap.appendChild(m));
    if (wrap.querySelector('video')) fig.classList.add('media-frame');
  });

  if (motion) {
    // staggered reveals; only opacity/transform, so keyboard focus still reaches everything
    const sel = '.section-header > *, .brief-grid > li, .vstepper, .results-subtitle, .results-divider, .results-desc, '
      + '.table-wrapper, .chart-container, .code-block, .comparison-table-wrapper, .qs-step, .resource-card, .citations, '
      + '.callout, .api-class, .showcase-chapters, figure.glass-card, .footer-content > *';
    let items = gsap.utils.toArray(sel).filter(n => !n.closest('[data-intro], .timeline-item, details'));
    items = items.filter(n => !items.some(o => o !== n && o.contains(n)));
    gsap.set(items, { opacity: 0, y: 24 });
    // IntersectionObserver, so a jump (anchor link, End key) can never leave a block hidden
    const revealer = new IntersectionObserver(entries => {
      const batch = entries.filter(e => e.isIntersecting || e.boundingClientRect.bottom < 0).map(e => e.target);
      if (!batch.length) return;
      batch.forEach(n => revealer.unobserve(n));
      gsap.to(batch, { opacity: 1, y: 0, duration: 0.8, ease: 'power3.out', stagger: 0.07, overwrite: true, clearProps: 'transform' });
    }, { rootMargin: '0px 0px -8% 0px' });
    items.forEach(n => revealer.observe(n));

    if (finePointer) {
      // glow follows the cursor on cards
      document.addEventListener('pointermove', e => {
        const card = e.target.closest && e.target.closest('.glass-card');
        if (!card) return;
        const r = card.getBoundingClientRect();
        card.style.setProperty('--mx', (e.clientX - r.left) + 'px');
        card.style.setProperty('--my', (e.clientY - r.top) + 'px');
      }, { passive: true });

      // slight tilt on video figures
      document.querySelectorAll('.media-frame').forEach(fig => {
        const m = fig.querySelector('.media');
        gsap.set(m, { transformPerspective: 1400 });
        const rx = gsap.quickTo(m, 'rotationX', { duration: 0.5, ease: 'power3' });
        const ry = gsap.quickTo(m, 'rotationY', { duration: 0.5, ease: 'power3' });
        fig.addEventListener('pointermove', e => {
          const r = m.getBoundingClientRect();
          ry(((e.clientX - r.left) / r.width - 0.5) * 3.5);
          rx(-((e.clientY - r.top) / r.height - 0.5) * 3);
        });
        fig.addEventListener('pointerleave', () => { rx(0); ry(0); });
      });

      // magnetic primary buttons
      document.querySelectorAll('.btn-primary, .nav-cta').forEach(btn => {
        const x = gsap.quickTo(btn, 'x', { duration: 0.4, ease: 'power3' });
        const y = gsap.quickTo(btn, 'y', { duration: 0.4, ease: 'power3' });
        btn.addEventListener('pointermove', e => {
          const r = btn.getBoundingClientRect();
          x((e.clientX - r.left - r.width / 2) * 0.28);
          y((e.clientY - r.top - r.height / 2) * 0.28);
        });
        btn.addEventListener('pointerleave', () => { x(0); y(0); });
      });
    }
  }

  // ── Steppers (home: the research journey; harness: one decision) ──
  document.querySelectorAll('.vstepper').forEach(stepper => {
    const tabs = Array.from(stepper.querySelectorAll('.vtab'));
    const panels = tabs.map(t => document.getElementById(t.getAttribute('aria-controls')));
    let current = -1, tour = null;
    const select = (i, animate) => {
      if (i === current) return;
      current = i;
      tabs.forEach((t, k) => {
        t.setAttribute('aria-selected', String(k === i));
        t.tabIndex = k === i ? 0 : -1;
        panels[k].hidden = k !== i;
      });
      if (motion && animate) {
        gsap.fromTo(panels[i], { opacity: 0, y: 14 }, { opacity: 1, y: 0, duration: 0.5, ease: 'power3.out', clearProps: 'transform' });
      }
    };
    const stopTour = () => { if (tour) { tour.kill(); tour = null; } };
    tabs.forEach((t, i) => {
      t.addEventListener('click', () => { stopTour(); select(i, true); });
      t.addEventListener('keydown', e => {
        const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
        if (!d) return;
        e.preventDefault();
        stopTour();
        const n = (i + d + tabs.length) % tabs.length;
        select(n, true);
        tabs[n].focus();
      });
    });
    const hasStart = stepper.dataset.start !== undefined;
    select(hasStart ? +stepper.dataset.start : tabs.length - 1, false);
    if (motion && !hasStart) {
      // first time it scrolls in: walk v1 → v2 → v3 once, so the progression is seen
      tour = gsap.timeline({ scrollTrigger: { trigger: stepper, start: 'top 70%', once: true } });
      tabs.forEach((t, i) => tour.call(() => select(i, true), null, i * 1.5));
      stepper.addEventListener('pointerdown', stopTour);
    }
  });

  // ── Code blocks: long ones start collapsed and open on click ──
  document.querySelectorAll('.code-block').forEach((block, n) => {
    const pre = block.querySelector('pre');
    const header = block.querySelector('.code-header');
    if (!pre || !header || pre.textContent.trim().split('\n').length <= 3) return;
    pre.id = pre.id || `code-${n}`;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'code-toggle';
    btn.setAttribute('aria-controls', pre.id);
    const set = open => {
      block.classList.toggle('is-collapsed', !open);
      btn.setAttribute('aria-expanded', String(open));
      btn.textContent = open ? 'Hide code' : 'Show code';
    };
    header.insertBefore(btn, header.querySelector('.copy-btn'));
    header.addEventListener('click', e => {
      if (e.target.closest('.copy-btn')) return;
      set(block.classList.contains('is-collapsed'));
      if (ScrollTrigger) ScrollTrigger.refresh();
    });
    set(false);
  });

  // ── World-model diagram: blocks arrive in order, bars grow ──
  if (motion) {
    document.querySelectorAll('.wm').forEach(wm => {
      const parts = wm.querySelectorAll('.wm-node, .wm-arrow, .wm-up, .wm-loop, .wm-loop-label, .wm-spec, .wm-bars, .wm-tiles > div');
      const bars = wm.querySelectorAll('.wm-bar i');
      gsap.set(parts, { opacity: 0, y: 10 });
      gsap.set(bars, { scaleX: 0 });
      new IntersectionObserver((es, io) => {
        if (!es.some(e => e.isIntersecting || e.boundingClientRect.bottom < 0)) return;
        io.disconnect();
        gsap.timeline()
          .to(parts, { opacity: 1, y: 0, duration: 0.45, ease: 'power3.out', stagger: 0.07, clearProps: 'transform' })
          .to(bars, { scaleX: 1, duration: 0.9, ease: 'power3.out', stagger: 0.15 }, '-=0.5');
      }, { rootMargin: '0px 0px -15% 0px' }).observe(wm);
    });
  }

  // ── Block diagrams: blocks arrive in order, connectors draw, then the return path ──
  if (motion) {
    document.querySelectorAll('.bd').forEach(bd => {
      const parts = bd.querySelectorAll('.bd-node, .bd-arrow');
      const rail = bd.querySelector('.bd-rail');
      gsap.set(parts, { opacity: 0, y: 12 });
      if (rail) gsap.set(rail, { opacity: 0 });
      new IntersectionObserver((es, io) => {
        if (!es.some(e => e.isIntersecting || e.boundingClientRect.bottom < 0)) return;
        io.disconnect();
        const tl = gsap.timeline();
        tl.to(parts, { opacity: 1, y: 0, duration: 0.45, ease: 'power3.out', stagger: 0.11, clearProps: 'transform' });
        if (rail) tl.to(rail, { opacity: 1, duration: 0.6, ease: 'power2.out' }, '-=0.1');
      }, { rootMargin: '0px 0px -15% 0px' }).observe(bd);
    });
  }

  // ── v1 / v2 architecture switch (built from the comparison table) ──
  const archTable = document.getElementById('arch-comparison');
  if (archTable) {
    const tableWrap = archTable.closest('.comparison-table-wrapper');
    const heads = Array.from(archTable.querySelectorAll('thead th')).map(th => th.textContent.trim());
    const arch = document.createElement('div');
    arch.className = 'arch';
    const sw = document.createElement('div');
    sw.className = 'arch-switch';
    sw.setAttribute('role', 'group');
    sw.setAttribute('aria-label', 'Architecture version');
    const grid = document.createElement('div');
    grid.className = 'arch-grid';
    archTable.querySelectorAll('tbody tr').forEach(tr => {
      const [name, v1, v2] = Array.from(tr.children).map(td => td.textContent.trim());
      const card = document.createElement('article');
      card.className = 'arch-card glass-card';
      const h = document.createElement('h3');
      h.textContent = name;
      card.appendChild(h);
      [['v1', v1], ['v2', v2]].forEach(([v, text]) => {
        const row = document.createElement('div');
        row.className = 'arch-val';
        row.dataset.v = v;
        const who = document.createElement('span');
        who.className = 'who';
        who.textContent = v;
        const what = document.createElement('span');
        what.className = 'what';
        what.textContent = text;
        row.append(who, what);
        card.appendChild(row);
      });
      grid.appendChild(card);
    });
    const modes = [['v1', heads[1]], ['v2', heads[2]], ['table', 'Side by side']];
    const show = mode => {
      arch.dataset.show = mode;
      sw.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === mode)));
      grid.hidden = mode === 'table';
      tableWrap.hidden = mode !== 'table';
      if (motion && mode !== 'table') {
        gsap.fromTo(grid.querySelectorAll(`.arch-val[data-v="${mode}"] .what`), { opacity: 0, y: 8 },
          { opacity: 1, y: 0, duration: 0.45, ease: 'power3.out', stagger: 0.03, clearProps: 'transform' });
      }
    };
    modes.forEach(([mode, label]) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.mode = mode;
      b.textContent = label;
      b.addEventListener('click', () => show(mode));
      sw.appendChild(b);
    });
    arch.append(sw, grid);
    tableWrap.parentNode.insertBefore(arch, tableWrap);
    show('v2');
  }

  // ── Horizon scrubber (v3: built from the RAM-grounded evaluation table) ──
  const ramTable = document.getElementById('ram-eval-table');
  if (ramTable) {
    const ks = Array.from(ramTable.querySelectorAll('thead th')).slice(1).map(th => th.textContent.trim());
    const rows = Array.from(ramTable.querySelectorAll('tbody tr')).map(tr => {
      const cells = Array.from(tr.children).map(td => td.textContent.trim());
      const label = cells[0];
      const pairs = cells.slice(1).map(c => c.split(' / '));
      const paired = pairs[0].length === 2;
      const nums = pairs.map(p => p.map(parseFloat));
      return {
        title: label.split(':')[0].split(' / ')[0],
        names: paired ? ['imagined', label.split(' / ')[1]] : ['imagined'],
        text: pairs, nums, max: Math.max(...nums.flat()),
      };
    });
    const box = document.createElement('div');
    box.className = 'horizon glass-card';
    const head = document.createElement('div');
    head.className = 'horizon-head';
    const kLabel = document.createElement('div');
    kLabel.className = 'horizon-k';
    const steps = document.createElement('div');
    steps.className = 'horizon-steps';
    steps.setAttribute('role', 'group');
    steps.setAttribute('aria-label', 'Imagination horizon in steps');
    head.append(kLabel, steps);
    const list = document.createElement('div');
    list.className = 'horizon-rows';
    list.setAttribute('aria-live', 'polite');
    const bars = rows.map(row => {
      const wrap = document.createElement('div');
      wrap.className = 'horizon-row';
      const h = document.createElement('h4');
      h.textContent = row.title;
      wrap.appendChild(h);
      const els = row.names.map((name, i) => {
        const bar = document.createElement('div');
        bar.className = 'hbar' + (i === 0 ? ' is-model' : '');
        const n = document.createElement('span');
        n.className = 'hbar-name';
        n.textContent = name;
        const track = document.createElement('span');
        track.className = 'hbar-track';
        const fill = document.createElement('span');
        fill.className = 'hbar-fill';
        track.appendChild(fill);
        const val = document.createElement('span');
        val.className = 'hbar-val';
        bar.append(n, track, val);
        wrap.appendChild(bar);
        return { bar, fill, val };
      });
      list.appendChild(wrap);
      return els;
    });
    const note = document.createElement('p');
    note.className = 'horizon-note';
    note.textContent = 'Lower is better in every row; the lower value of each pair is highlighted. Bars are scaled per metric.';
    const pick = i => {
      steps.querySelectorAll('button').forEach((b, k) => b.setAttribute('aria-pressed', String(k === i)));
      kLabel.innerHTML = '';
      kLabel.append(`${ks[i]} imagined step${ks[i] === '1' ? '' : 's'}`);
      const small = document.createElement('small');
      small.textContent = `≈ ${(parseFloat(ks[i]) * 0.4).toFixed(1)} s of play`;
      kLabel.appendChild(small);
      rows.forEach((row, r) => {
        const nums = row.nums[i];
        bars[r].forEach((b, j) => {
          b.fill.style.setProperty('--v', (nums[j] / row.max).toFixed(4));
          b.val.textContent = row.text[i][j];
          b.bar.classList.toggle('is-lower', nums.length === 2 && nums[j] < nums[1 - j]);
        });
      });
    };
    ks.forEach((k, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = 'k=' + k;
      b.addEventListener('click', () => pick(i));
      steps.appendChild(b);
    });
    box.append(head, list, note);
    const tableWrap = ramTable.closest('.table-wrapper');
    const details = document.createElement('details');
    details.className = 'table-details';
    const summary = document.createElement('summary');
    summary.textContent = 'Show all horizons as a table';
    tableWrap.parentNode.insertBefore(box, tableWrap);
    tableWrap.parentNode.insertBefore(details, tableWrap);
    details.append(summary, tableWrap);
    pick(0);
    if (motion) {
      gsap.set(box, { opacity: 0, y: 24 });
      // enters at k=1, then steps out to the longest horizon once so the drift is seen
      const tl = gsap.timeline({ scrollTrigger: { trigger: box, start: 'top 78%', once: true } });
      tl.to(box, { opacity: 1, y: 0, duration: 0.7, ease: 'power3.out', clearProps: 'transform' });
      ks.forEach((k, i) => { if (i) tl.call(() => pick(i), null, 0.5 + i * 0.75); });
      box.addEventListener('pointerdown', () => tl.kill());
    }
  }

  // ── Charts: SVG line charts built from the table they sit under ──
  const NS = 'http://www.w3.org/2000/svg';
  const svgEl = (name, attrs, parent) => {
    const n = document.createElementNS(NS, name);
    Object.keys(attrs || {}).forEach(k => n.setAttribute(k, attrs[k]));
    if (parent) parent.appendChild(n);
    return n;
  };
  function initChart(host) {
    const table = document.getElementById(host.dataset.table);
    if (!table) return;
    const cols = host.dataset.cols.split(',').map(Number);
    const names = host.dataset.names.split('|');
    const yMax = parseFloat(host.dataset.ymax);
    const decimals = parseInt(host.dataset.decimals || '1', 10);
    const trs = Array.from(table.querySelectorAll('tbody tr'));
    const xs = trs.map(tr => (host.dataset.xprefix || '') + tr.children[0].textContent.replace(/[^\d.]/g, ''));
    const series = cols.map(c => trs.map(tr => parseFloat(tr.children[c].textContent)));
    const best = host.dataset.best ? host.dataset.best.split(',').map(Number) : null;
    let drawn = false;

    const draw = () => {
      const W = Math.max(280, host.clientWidth), H = 300;
      const pad = { top: 44, right: 22, bottom: 40, left: W < 480 ? 44 : 60 };
      const cw = W - pad.left - pad.right, ch = H - pad.top - pad.bottom;
      const x = i => pad.left + (i / (xs.length - 1)) * cw;
      const y = v => pad.top + ch - (v / yMax) * ch;
      host.innerHTML = '';
      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': host.dataset.label || '' }, host);
      for (let g = 0; g <= 5; g++) {
        const gy = pad.top + (g / 5) * ch;
        svgEl('line', { class: 'grid', x1: pad.left, x2: pad.left + cw, y1: gy, y2: gy }, svg);
        svgEl('text', { x: pad.left - 8, y: gy + 4, 'text-anchor': 'end' }, svg).textContent = (yMax * (5 - g) / 5).toFixed(decimals);
      }
      const every = W < 480 && xs.length > 5 ? 2 : 1;
      xs.forEach((label, i) => {
        if (i % every && i !== xs.length - 1) return;
        svgEl('text', { x: x(i), y: H - 12, 'text-anchor': 'middle' }, svg).textContent = label;
      });
      svgEl('text', { class: 'axis-title', x: pad.left, y: 16 }, svg).textContent = host.dataset.ylabel || '';
      const lines = [], dots = [];
      const endLabels = [];
      series.forEach((vals, s) => {
        const pts = vals.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`);
        svgEl('path', { class: `area s${s}f`, d: `M${pts.join('L')}L${x(xs.length - 1)},${y(0)}L${x(0)},${y(0)}Z` }, svg);
        lines.push(svgEl('path', { class: `line s${s}`, d: `M${pts.join('L')}` }, svg));
        vals.forEach((v, i) => dots.push(svgEl('circle', { class: `dot s${s}f`, cx: x(i), cy: y(v), r: 4.5 }, svg)));
        const last = vals.length - 1;
        const lab = svgEl('text', { class: `val-text s${s}t`, x: x(last) - 8, y: y(vals[last]) - 12, 'text-anchor': 'end' }, svg);
        lab.textContent = trs[last].children[cols[s]].textContent.replace('★', '').trim();
        endLabels.push(lab);
      });
      // end values that sit close together are stacked instead of overprinting
      endLabels.sort((a, b) => b.getAttribute('y') - a.getAttribute('y')).forEach((lab, i, all) => {
        if (i && all[i - 1].getAttribute('y') - lab.getAttribute('y') < 15) lab.setAttribute('y', all[i - 1].getAttribute('y') - 15);
      });
      // legend, top right (stacked on narrow screens)
      let lx = pad.left + cw;
      names.slice().reverse().forEach((name, k) => {
        const s = names.length - 1 - k;
        const narrow = W < 560;
        const ly = narrow ? 14 + s * 16 : 16;
        const t = svgEl('text', { class: 'legend-text', x: lx, y: ly, 'text-anchor': 'end' }, svg);
        t.textContent = name;
        const w = t.getComputedTextLength ? t.getComputedTextLength() : name.length * 7;
        svgEl('rect', { class: `s${s}f`, x: lx - w - 20, y: ly - 6, width: 14, height: 4, rx: 2 }, svg);
        if (!narrow) lx -= w + 40;
      });
      if (best) {
        const bx = x(best[1]), by = y(series[best[0]][best[1]]);
        svgEl('circle', { class: 'best', cx: bx, cy: by, r: 10 }, svg);
        svgEl('text', { class: 'best-text', x: bx - 16, y: by + 22, 'text-anchor': 'end' }, svg).textContent = 'Best ★';
      }
      if (motion && !drawn) {
        // the chart draws itself when it enters view
        lines.forEach(l => {
          const len = l.getTotalLength();
          gsap.set(l, { strokeDasharray: len, strokeDashoffset: len });
        });
        const extras = svg.querySelectorAll('.area, .val-text, .best, .best-text');
        gsap.set(dots, { scale: 0, transformOrigin: '50% 50%' });
        gsap.set(extras, { opacity: 0 });
        const tl = gsap.timeline({ scrollTrigger: { trigger: host, start: 'top 82%', once: true }, onStart: () => { drawn = true; } });
        tl.to(lines, { strokeDashoffset: 0, duration: 1.4, ease: 'power2.inOut', stagger: 0.25 })
          .to(dots, { scale: 1, duration: 0.4, ease: 'back.out(2)', stagger: 0.03 }, 0.5)
          .to(extras, { opacity: (i, n) => n.classList.contains('area') ? 0.1 : 1, duration: 0.6, clearProps: 'opacity' }, 1.2);
      }
    };
    draw();
    let w = host.clientWidth;
    new ResizeObserver(() => {
      if (host.clientWidth === w) return;
      w = host.clientWidth;
      if (motion && !drawn) ScrollTrigger.getAll().forEach(st => { if (st.trigger === host) st.kill(); });
      draw();
    }).observe(host);
  }
  document.querySelectorAll('.chart[data-table]').forEach(initChart);

  if (motion) window.addEventListener('load', () => ScrollTrigger.refresh());
});
