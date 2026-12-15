"use strict";

const recordDialog = document.getElementById("record-dialog");
const streamList = document.getElementById("record-streams");
const recordSubmit = document.getElementById("record-submit");
const recordStatus = document.getElementById("record-status");
const recordRegion = document.getElementById("record-progress-region");
const recordProgress = document.getElementById("record-progress");
const recordPath = document.getElementById("record-path");
let pollingRecording = false;

function display_recording(status) {
  const running = status.status === "running";
  recordSubmit.disabled = running || !streamList.querySelector(":checked");
  recordRegion.hidden = status.status === "idle";
  recordProgress.hidden = !running;
  update_record_button();
  recordPath.textContent = (status.status === "fail" ? status.directory : status.path) || "";
  if (running) {
    const stage = {prepare: "准备录制", solve: "轨迹求解", refine: "接触调整", record: "正在录制…",
      finalize: "写入文件", complete: "已保存", fail: "录制失败"}[status.phase];
    recordProgress.value = status.progress;
    const eta = status.remaining_s == null
      ? "正在估算剩余时间"
      : `预计剩余 ${format_duration(status.remaining_s)}`;
    recordStatus.textContent = `${stage} · ${Math.floor(100 * status.progress)}% · ${eta}`;
  } else {
    recordStatus.textContent = status.status === "success" ? "已保存" : status.error || "";
  }
}

async function poll_recording() {
  if (pollingRecording) return;
  pollingRecording = true;
  try {
    let status;
    do {
      status = await fetch("/api/recording", {cache: "no-store"}).then(read_json_response);
      display_recording(status);
      if (status.status === "running") await new Promise(resolve => setTimeout(resolve, 400));
    } while (status.status === "running");
  } catch (error) {
    display_recording({status: "fail", error: error.message});
  } finally {
    pollingRecording = false;
  }
}

document.getElementById("record-open").addEventListener("click", async () => {
  try {
    const status = await fetch("/api/recording", {cache: "no-store"}).then(read_json_response);
    if (!streamList.childElementCount) {
      for (const stream of status.streams) {
        const label = document.createElement("label");
        const input = document.createElement("input");
        input.type = "checkbox";
        input.value = stream;
        input.checked = true;
        label.append(input, document.createTextNode(stream));
        streamList.append(label);
      }
    }
    display_recording(status);
    recordDialog.showModal();
    if (status.status === "running") poll_recording();
  } catch (error) {
    display_recording({status: "fail", error: error.message});
  }
});
streamList.addEventListener("change", () => {
  if (!pollingRecording) recordSubmit.disabled = !streamList.querySelector(":checked");
});
document.getElementById("record-close").addEventListener("click", () => recordDialog.close());
document.getElementById("record-form").addEventListener("submit", async event => {
  event.preventDefault();
  recordSubmit.disabled = true;
  try {
    const only = Array.from(streamList.querySelectorAll(":checked"), checkbox => checkbox.value);
    const status = await post_json("/api/recording", {only, revision: state.workbench_revision});
    display_recording(status);
    recordDialog.close();
    poll_recording();
  } catch (error) {
    recordDialog.close();
    display_recording({status: "fail", error: error.message});
  }
});

poll_recording();
