(() => {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  /* ---------------------------------------------------------------------
     Video card: a small, real demo of the SSIM vs. expression sweep.
     This is a sample illustration, not measured output.
     --------------------------------------------------------------------- */
  const screen = document.querySelector("[data-demo-screen]");

  if (screen) {
    const card = screen.closest(".video-card");
    const curve = card.querySelector("#demo-curve");
    const progress = card.querySelector("#demo-progress");
    const exprEl = card.querySelector("#demo-expr");
    const ssimEl = card.querySelector("#demo-ssim");
    const timeEl = card.querySelector("#demo-time");
    const labelEl = card.querySelector("[data-demo-label]");

    const DURATION = 8000;
    let rafId = 0;
    let playing = false;
    let ended = false;
    let elapsed = 0;
    let lastTs = 0;

    const render = (p) => {
      const t = Math.min(1, Math.max(0, p));
      curve.style.strokeDashoffset = String(1 - t);
      progress.style.transform = `scaleX(${t})`;

      const expr = Math.round(12 + t * 288);
      const ssim = (0.31 + 0.55 * (1 - Math.pow(1 - t, 2.6))).toFixed(2);
      const seconds = Math.min(8, Math.floor(t * 8));

      exprEl.textContent = String(expr);
      ssimEl.textContent = ssim;
      timeEl.textContent = `0:0${seconds}`;
    };

    const setLabel = (label) => {
      labelEl.textContent = label;
    };

    const frame = (ts) => {
      if (!playing) return;
      if (!lastTs) lastTs = ts;
      elapsed += ts - lastTs;
      lastTs = ts;

      const p = Math.min(elapsed / DURATION, 1);
      render(p);

      if (p >= 1) {
        playing = false;
        ended = true;
        screen.setAttribute("aria-pressed", "false");
        setLabel("Replay sample fidelity sweep");
        return;
      }

      rafId = requestAnimationFrame(frame);
    };

    const toggle = () => {
      if (playing) {
        playing = false;
        cancelAnimationFrame(rafId);
        screen.setAttribute("aria-pressed", "false");
        setLabel("Resume sample fidelity sweep");
        return;
      }

      if (ended) {
        elapsed = 0;
        ended = false;
        render(0);
      }

      if (reduceMotion.matches) {
        elapsed = DURATION;
        ended = true;
        render(1);
        screen.setAttribute("aria-pressed", "false");
        setLabel("Replay sample fidelity sweep");
        return;
      }

      playing = true;
      lastTs = 0;
      screen.setAttribute("aria-pressed", "true");
      setLabel("Pause sample fidelity sweep");
      rafId = requestAnimationFrame(frame);
    };

    screen.addEventListener("click", toggle);
    render(0);
  }

  /* ---------------------------------------------------------------------
     Scroll reveals. Kept subtle and skipped under reduced motion.
     --------------------------------------------------------------------- */
  const revealEls = Array.from(document.querySelectorAll(".reveal"));

  if (!revealEls.length) return;

  const showAll = () => revealEls.forEach((el) => el.classList.add("is-visible"));

  if (reduceMotion.matches || !("IntersectionObserver" in window)) {
    showAll();
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      });
    },
    { threshold: 0.16, rootMargin: "0px 0px -36px 0px" }
  );

  revealEls.forEach((el) => observer.observe(el));
})();
