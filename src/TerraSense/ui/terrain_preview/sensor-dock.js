"use strict";

const dock = document.getElementById("sensor-dock");
const dockBody = document.getElementById("dock-body");
const dockHandle = document.getElementById("dock-handle");
const collapseButton = document.getElementById("dock-collapse");
const floatButton = document.getElementById("dock-float");
const opticalViews = Array.from(dock.querySelectorAll(".optical-grid img"));
let tofRig = "both";
const imuView = {left: "thigh", right: "thigh", waist: false};
const imuParts = ["thigh", "shank", "foot", "off"];
const imuLabels = {
  left: ["左·大腿", "左·小腿", "左·足部", "左·关"],
  right: ["右·大腿", "右·小腿", "右·足部", "右·关"],
};
let displayedFrame = null;
let loadingFrame = false;
let drag = null;

function update_sensor_charts() {
  if (dockBody.hidden) return;
  const trajectory = state && state.walk.trajectory;
  for (const kind of ["tof", "imu"]) {
    const image = document.getElementById(`dock-${kind}-chart`);
    image.closest("section").hidden = !trajectory;
    const allOff = kind === "imu" && imuView.left === "off" && imuView.right === "off" && !imuView.waist;
    image.hidden = !trajectory || allOff;
    if (kind === "imu") document.getElementById("imu-key").hidden = image.hidden;
    if (image.hidden) { image.removeAttribute("src"); continue; }
    const query = new URLSearchParams({kind, revision: state.workbench_revision});
    if (kind === "tof") {
      query.set("rig", tofRig);
    } else {
      query.set("left", imuView.left);
      query.set("right", imuView.right);
      query.set("waist", imuView.waist ? "1" : "0");
    }
    const uri = `/api/sensors/chart?${query}`;
    if (image.getAttribute("src") !== uri) image.src = uri;
  }
}

async function update_rgb_preview() {
  if (dockBody.hidden || loadingFrame || !state) return;
  const ready = state.human.ready;
  dock.querySelector(".optical-grid").hidden = !ready;
  document.getElementById("dock-empty").hidden = ready;
  if (!ready) {
    displayedFrame = null;
    for (const image of opticalViews) { image.hidden = true; image.removeAttribute("src"); }
    return;
  }
  const revision = state.frame_revision;
  const sceneRevision = state.workbench_revision;
  if (displayedFrame === revision) return;
  loadingFrame = true;
  try {
    const blobs = await Promise.all(opticalViews.map(async image => {
      const [rig, mode] = image.id.split("-");
      const query = new URLSearchParams({rig, mode, frame: revision});
      const response = await fetch(`/api/sensors/rgb?${query}`, {cache: "no-store"});
      if (!response.ok) throw Error(String(response.status));
      return response.blob();
    }));
    if (state.human.ready && !dockBody.hidden && state.workbench_revision === sceneRevision
        && (state.frame_revision === revision || state.walk.trajectory?.playing)) {
      opticalViews.forEach((image, index) => {
        const previous = image.getAttribute("src");
        image.src = URL.createObjectURL(blobs[index]);
        image.hidden = false;
        if (previous) URL.revokeObjectURL(previous);
      });
      displayedFrame = revision;
      document.getElementById("dock-status").textContent = "";
    }
  } catch (error) {
    if (error.message !== "409") document.getElementById("dock-status").textContent = "传感器图像读取失败";
  } finally {
    loadingFrame = false;
    if (state.frame_revision !== revision && !dockBody.hidden) requestAnimationFrame(update_rgb_preview);
  }
}

for (const button of dock.querySelectorAll("[data-tof-rig]")) {
  button.addEventListener("click", () => {
    tofRig = button.dataset.tofRig;
    for (const tab of dock.querySelectorAll("[data-tof-rig]")) tab.setAttribute("aria-pressed", String(tab === button));
    update_sensor_charts();
  });
}
for (const button of dock.querySelectorAll("[data-imu-side]")) {
  button.addEventListener("click", () => {
    const side = button.dataset.imuSide;
    if (side === "waist") {
      imuView.waist = !imuView.waist;
      button.setAttribute("aria-pressed", String(imuView.waist));
    } else {
      const index = (imuParts.indexOf(imuView[side]) + 1) % imuParts.length;
      imuView[side] = imuParts[index];
      button.textContent = imuLabels[side][index];
      button.setAttribute("aria-pressed", String(imuView[side] !== "off"));
    }
    update_sensor_charts();
  });
}
for (const tab of document.querySelectorAll("[data-scene-tab]")) {
  tab.addEventListener("click", () => {
    for (const sheet of document.querySelectorAll("[data-scene-sheet]")) sheet.hidden = sheet.dataset.sceneSheet !== tab.dataset.sceneTab;
    for (const item of document.querySelectorAll("[data-scene-tab]")) item.setAttribute("aria-pressed", String(item === tab));
  });
}
collapseButton.addEventListener("click", () => {
  dockBody.hidden = !dockBody.hidden;
  dock.classList.toggle("collapsed", dockBody.hidden);
  dock.parentElement.classList.toggle("dock-collapsed", dockBody.hidden);
  collapseButton.textContent = dockBody.hidden ? "展开" : "收起";
  collapseButton.setAttribute("aria-expanded", String(!dockBody.hidden));
  if (dock.classList.contains("floating")) place_dock(dock.offsetLeft, dock.offsetTop);
  if (!dockBody.hidden) { update_sensor_charts(); update_rgb_preview(); }
});
function place_dock(x, y) {
  dock.style.left = Math.max(0, Math.min(x, innerWidth - dock.offsetWidth)) + "px";
  dock.style.top = Math.max(0, Math.min(y, innerHeight - dockHandle.offsetHeight)) + "px";
}
floatButton.addEventListener("click", () => {
  const rect = dock.getBoundingClientRect();
  const floating = dock.classList.toggle("floating");
  dock.parentElement.classList.toggle("dock-floating", floating);
  floatButton.textContent = floating ? "固定" : "浮动";
  floatButton.setAttribute("aria-pressed", String(floating));
  if (floating) place_dock(rect.left, rect.top);
  else { dock.style.removeProperty("left"); dock.style.removeProperty("top"); }
});
dockHandle.addEventListener("pointerdown", event => {
  if (!dock.classList.contains("floating") || event.target.closest("button")) return;
  const rect = dock.getBoundingClientRect();
  drag = {x: event.clientX - rect.left, y: event.clientY - rect.top};
  dockHandle.setPointerCapture(event.pointerId);
});
dockHandle.addEventListener("pointermove", event => {
  if (drag) place_dock(event.clientX - drag.x, event.clientY - drag.y);
});
dockHandle.addEventListener("lostpointercapture", () => { drag = null; });
window.addEventListener("resize", () => {
  if (dock.classList.contains("floating")) place_dock(dock.offsetLeft, dock.offsetTop);
});
