(() => {
  const minimumScale = 0.6;
  const maximumScale = 2.5;
  const scaleStep = 0.25;

  document.querySelectorAll(".graph-controls").forEach((controls) => {
    const viewportId = controls.dataset.graphTarget;
    const viewport = viewportId ? document.getElementById(viewportId) : null;
    const graph = viewport?.querySelector(".zoomable-graph");
    const readout = controls.querySelector("[data-zoom-level]");

    if (!viewport || !graph || !readout) {
      return;
    }

    let scale = 1;
    controls.addEventListener("click", (event) => {
      const target = event.target;
      if (!(target instanceof Element)) {
        return;
      }

      const action = target.closest("[data-zoom-action]")?.getAttribute("data-zoom-action");
      if (action === "in") {
        scale = Math.min(maximumScale, scale + scaleStep);
      } else if (action === "out") {
        scale = Math.max(minimumScale, scale - scaleStep);
      } else if (action === "reset") {
        scale = 1;
      } else {
        return;
      }

      graph.style.transform = `scale(${scale})`;
      readout.textContent = `${Math.round(scale * 100)}%`;
      viewport.dataset.zoomScale = String(scale);
    });
  });
})();
