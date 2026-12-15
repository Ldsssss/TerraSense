"use strict";

const get_element = (id) => document.getElementById(id);
const config_controls = get_element("config-controls");
const load_button = get_element("load-config");
const config_dropdown = get_element("config-dropdown");
const create_button = get_element("create-config");
const delete_button = get_element("delete-config");
const current_config_name = get_element("current-config-name");
const config_dialog = get_element("config-create-dialog");
const config_create_form = get_element("config-create-form");
const config_name = get_element("config-name");
const confirm_create = get_element("confirm-create-config");
const cancel_create = get_element("cancel-create-config");
const reload_button = get_element("reload-config");
const scene_form = get_element("scene-form");
const scene_fields = get_element("scene-fields");
const add_terrain = get_element("add-terrain");
const terrain_segments = get_element("terrain-segments");
const move_up = get_element("move-segment-up");
const move_down = get_element("move-segment-down");
const remove_segment = get_element("remove-segment");
const material_category_select = get_element("material-category");
const material_swatches = get_element("material-swatches");
const viewport = get_element("viewport");
const terrain_image = get_element("terrain-image");
const camera_buttons = Array.from(document.querySelectorAll("[data-camera]"));
const reset_button = get_element("reset-camera");
const human_selector = get_element("human-model");
const human_focus = get_element("human-focus");
const walk_seek = get_element("walk-seek");
const walk_play = get_element("toggle-play");
const walk_generate = get_element("generate-walk");
const walk_generation_progress_region = get_element("walk-generation-progress-region");
const walk_generation_progress = get_element("walk-generation-progress");
const walk_generation_progress_status = get_element("walk-generation-progress-status");
const render_frequency_input = get_element("render-frequency");
const configurable_panels = get_element("configurable-panels");
const panel_actions = {
  human_physical: "human-physical-fields", human_geometry: "human-geometry-fields", human_joint: "left-joint-fields",
  walk_parameter: "walk-fields", walk_segment_parameter: "walk-segment-fields",
  walk_individual: "walk-individual-fields", walk_rate_limit: "walk-rate-fields",
};
const number_display = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 6 });

function fill_localized_text(context, text, ...coordinates) {
  const displayed_text = window.LocalizedText
    ? window.LocalizedText.translate_text(String(text)) : String(text);
  context.fillText(displayed_text, ...coordinates);
}

let state = null;
let initialized = false;
let file_busy = false;
let requests = Promise.resolve();
let dragging = null;
let camera_request = false;
let render_task = null;
let render_requested = false;
let displayed_revision = null;
let previous_image_url = null;
let playback_poll = null;
let playback_poll_started_at = null;
let generation_pending = false;
let generation_poll = null;
let selected_material_category = null;
let pending_panel_config = null;
let dragged_panel = null;

function set_save_status(status, message) {
  get_element("save-status").dataset.state = status;
  get_element("save-status-text").textContent = message;
}

function show_feedback(id, message = "", error = false) {
  const feedback = get_element(id);
  feedback.textContent = message;
  feedback.hidden = !message;
  feedback.dataset.state = error ? "error" : "idle";
}

function show_preview_feedback(message, { error = false, busy = false } = {}) {
  show_feedback("preview-feedback", message, error);
  viewport.setAttribute("aria-busy", String(busy));
}

function update_controls() {
  const editor = (state && state.editor);
  const blocked = file_busy || !initialized;
  load_button.disabled = blocked;
  create_button.disabled = blocked;
  delete_button.disabled = blocked || !(state && state.can_delete_config);
  config_name.disabled = blocked;
  confirm_create.disabled = blocked;
  cancel_create.disabled = blocked;
  for (const button of config_dropdown.querySelectorAll("button")) button.disabled = blocked;
  reload_button.disabled = blocked || !editor;
  scene_form.hidden = !editor;
  scene_fields.disabled = blocked || !editor;
  move_up.disabled = !(editor && editor.can_move_up);
  move_down.disabled = !(editor && editor.can_move_down);
  remove_segment.disabled = !(editor && editor.can_remove);
  for (const button of camera_buttons) {
    button.disabled = !(editor && editor.has_preview);
    button.setAttribute("aria-pressed", String(button.dataset.camera === (editor && editor.camera_preset)));
  }
  reset_button.disabled = !(editor && editor.has_preview);
  viewport.dataset.ready = String(Boolean((editor && editor.has_preview)));
  render_panel_configs();
}

function render_options(select, options, first_label) {
  const selected = select.value;
  select.replaceChildren();
  if (first_label) select.append(new Option(first_label, ""));
  for (const { value, label } of options) select.append(new Option(label, value));
  if (Array.from(select.options).some(option => option.value === selected)) select.value = selected;
}

function render_segments(editor) {
  terrain_segments.replaceChildren();
  const shape_by_terrain = {LG: "flat", RA: "slope-up", RD: "slope-down", SA: "stairs-up", SD: "stairs-down"};
  for (const segment of editor.segments) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "terrain-button";
    button.dataset.segmentIndex = String(segment.index);
    button.setAttribute("aria-pressed", String(segment.index === editor.active_index));
    const icon = document.createElement("span");
    icon.className = `terrain-shape shape-${shape_by_terrain[segment.terrain]}`;
    icon.setAttribute("aria-hidden", "true");
    const name = document.createElement("span");
    name.className = "segment-name";
    name.textContent = segment.label;
    const position = document.createElement("span");
    position.className = "segment-meta";
    if (segment.start_x_m != null) {
      position.textContent = `X ${number_display.format(segment.start_x_m)} m`;
      if (segment.end_x_m != null && segment.start_z_m != null && segment.end_z_m != null) {
        position.title = `行进区间 X ${number_display.format(segment.start_x_m)} → ${number_display.format(segment.end_x_m)} m · 路面高程 Z ${number_display.format(segment.start_z_m)} → ${number_display.format(segment.end_z_m)} m`;
      }
    }
    button.append(icon, name, position);
    button.addEventListener("click", () => send_edit("select", { index: segment.index }));
    item.append(button);
    terrain_segments.append(item);
  }
  get_element("segment-actions").hidden = editor.active_index == null;
}

function render_fields(container, fields, action) {
  const index = new Map(Array.from(container.querySelectorAll("input"), input => [input.name, input]));
  const matching_fields = fields.length === index.size && fields.every(field => index.has(field.key));
  if (!matching_fields) container.replaceChildren();

  for (const field of fields) {
    let input = matching_fields ? index.get(field.key) : null;
    if (!input) {
      const label = document.createElement("label");
      label.className = "dimension-row";
      const name = document.createElement("span");
      name.className = "field-label";
      const wrapper = document.createElement("span");
      wrapper.className = "input-wrap";
      input = document.createElement("input");
      input.type = "number";
      input.name = field.key;
      input.addEventListener("change", () => {
        const edit = Object.hasOwn(panel_actions, action) ? send_panel_edit : send_edit;
        const target = ["walk_segment_parameter", "walk_individual"].includes(action) ? {
          segment_id: container.dataset.segmentId, scope: container.dataset.scope,
        } : {};
        edit(action, { key: input.name, value: input.value, ...target });
      });
      input.addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          input.blur();
        }
      });
      const unit = document.createElement("span");
      unit.className = "input-unit";
      wrapper.append(input, unit);
      label.append(name, wrapper);
      container.append(label);
    }
    const wrapper = input.parentElement;
    wrapper.parentElement.querySelector(".field-label").textContent = field.source_label
      ? `${field.label} · ${field.source_label}` : field.label;
    wrapper.querySelector(".input-unit").textContent = field.unit || "";
    input.placeholder = field.placeholder ?? "";
    input.step = field.step == null ? "any" : field.step;
    input.inputMode = input.step === "1" ? "numeric" : "decimal";
    input.min = field.min == null ? "" : field.min;
    input.max = field.max == null ? "" : field.max;
    input.title = field.error || "";
    input.setAttribute("aria-invalid", String(Boolean(field.error)));
    if (document.activeElement !== input) {
      input.value = field.value == null ? "" : field.value;
    }
  }
}

function render_materials(materials, id, categories) {
  const current = materials.find(material => material.id === id);
  if (!categories.some(category => category.id === selected_material_category)) {
    selected_material_category = current && current.ui_enabled
      ? current.category_id : categories[0]?.id;
  }
  render_options(material_category_select, categories.map(category => ({
    value: category.id, label: category.label,
  })));
  material_category_select.value = selected_material_category || "";
  const visible_materials = materials.filter(material =>
    material.ui_enabled && material.category_id === selected_material_category);
  material_swatches.replaceChildren();
  for (const material of visible_materials) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "material-swatch";
    button.dataset.materialId = material.id;
    button.title = [material.label || material.id, material.source, material.texture_scale_note]
      .filter(Boolean).join(" · ");
    const preview = document.createElement(material.thumbnail_url ? "img" : "span");
    preview.className = "swatch-preview";
    preview.dataset.material = material.id;
    if (material.thumbnail_url) {
      preview.src = material.thumbnail_url;
      preview.alt = "";
      preview.loading = "lazy";
    } else if (material.rgba) {
      const [r, g, b, a] = material.rgba;
      preview.style.backgroundColor = `color(srgb ${r} ${g} ${b} / ${a})`;
    }
    const title = document.createElement("span");
    title.className = "swatch-label";
    title.textContent = material.label || material.id;
    const detail = document.createElement("span");
    detail.className = "swatch-detail";
    const size = material.texture_size_m;
    const size_label = Array.isArray(size) && size.length === 2
      ? `周期 ${size.map(value => number_display.format(value)).join("×")} m`
      : "尺度待校准";
    detail.textContent = [size_label, material.license].filter(Boolean).join(" · ");
    button.append(preview, title, detail);
    button.addEventListener("click", () => send_edit("set_material", { material_id: material.id }));
    material_swatches.append(button);
  }
  for (const button of material_swatches.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.materialId === id));
  }
  const material = materials.find(entry => entry.id === id);
  const source = material && material.category_id === selected_material_category
    ? material.source : "";
  show_feedback("material-source", source ? `来源 ${source}` : "");
}

function render_boundaries(editor, materials) {
  const section = get_element("boundary-editor");
  const container = get_element("boundary-fields");
  section.hidden = editor.active_index == null;
  container.replaceChildren();
  if (editor.active_index == null) return;

  const active = editor.segments[editor.active_index];
  for (const [side, title] of [["left", "左侧"], ["right", "右侧"]]) {
    const boundary = active.boundaries && active.boundaries[side] || null;
    const card = document.createElement("div");
    card.className = "boundary-side";
    const heading = document.createElement("strong");
    heading.textContent = title;
    const kind_label = document.createElement("label");
    kind_label.className = "boundary-control";
    const kind_caption = document.createElement("span");
    kind_caption.textContent = "类型";
    const kind_select = document.createElement("select");
    for (const [value, label] of [["none", "无边界"], ["wall", "墙"], ["fence", "围栏"]]) {
      kind_select.append(new Option(label, value));
    }
    kind_select.value = boundary ? boundary.type : "none";
    kind_select.addEventListener("change", () => send_edit("set_boundary", {
      side, type: kind_select.value,
    }));
    kind_label.append(kind_caption, kind_select);
    card.append(heading, kind_label);

    if (boundary) {
      const material_label = document.createElement("label");
      material_label.className = "boundary-control";
      const material_caption = document.createElement("span");
      material_caption.textContent = "贴图";
      const material_select = document.createElement("select");
      for (const material of materials.filter(item =>
        Array.isArray(item.boundary_types) && item.boundary_types.includes(boundary.type))) {
        material_select.append(new Option(material.label || material.id, material.id));
      }
      material_select.value = boundary.material_id;
      material_select.addEventListener("change", () => send_edit("set_boundary_material", {
        side, material_id: material_select.value,
      }));
      material_label.append(material_caption, material_select);
      card.append(material_label);

      const fields = boundary.type === "wall"
        ? [["height_m", "高度", "m", 0.01, "0.01"], ["thickness_m", "厚度", "m", 0.01, "0.01"]]
        : [["height_m", "高度", "m", 0.01, "0.01"],
          ["post_spacing_m", "立柱间距", "m", 0.01, "0.01"],
          ["post_width_m", "立柱宽度", "m", 0.01, "0.01"],
          ["rail_count", "横杆数量", "根", 1, "1"],
          ["rail_width_m", "横杆宽度", "m", 0.01, "0.01"]];
      for (const [key, label, unit, minimum, step] of fields) {
        const row = document.createElement("label");
        row.className = "dimension-row boundary-dimension-row";
        const caption = document.createElement("span");
        caption.className = "field-label";
        caption.textContent = label;
        const wrap = document.createElement("span");
        wrap.className = "input-wrap";
        const input = document.createElement("input");
        input.type = "number";
        input.name = key;
        input.min = String(minimum);
        input.step = step;
        input.value = boundary.params[key];
        input.addEventListener("change", () => send_edit("set_boundary_field", {
          side, key, value: input.value,
        }));
        input.addEventListener("keydown", event => {
          if (event.key === "Enter") {
            event.preventDefault();
            input.blur();
          }
        });
        const unit_label = document.createElement("span");
        unit_label.className = "input-unit";
        unit_label.textContent = unit;
        wrap.append(input, unit_label);
        row.append(caption, wrap);
        card.append(row);
      }
    }
    container.append(card);
  }
}

function append_lighting_number(container, title, value, light_id, key, axis, bounds = {}) {
  const label = document.createElement("label");
  label.className = "sensor-number";
  const caption = document.createElement("span");
  caption.textContent = title;
  const input = document.createElement("input");
  input.type = "number";
  input.step = bounds.step || "0.01";
  if (bounds.min != null) input.min = bounds.min;
  if (bounds.max != null) input.max = bounds.max;
  input.value = value;
  input.addEventListener("change", () => send_edit("set_lighting_field", {
    light_id, key, ...(axis == null ? {} : { axis }), value: Number(input.value),
  }));
  label.append(caption, input);
  container.append(label);
}

function append_lighting_vector(container, title, values, light_id, key, axis_labels,
                                unit, bounds = {}) {
  const fieldset = document.createElement("fieldset");
  fieldset.className = "sensor-vector";
  if (values.length === 2) fieldset.classList.add("sensor-vector-two");
  const legend = document.createElement("legend");
  legend.textContent = `${title} (${unit})`;
  fieldset.append(legend);
  values.forEach((value, axis) => {
    const axis_bounds = Array.isArray(bounds) ? bounds[axis] : bounds;
    append_lighting_number(fieldset, axis_labels[axis], value, light_id, key, axis, axis_bounds);
  });
  container.append(fieldset);
}

function append_lighting_toggle(container, label_text, light_id, key, checked) {
  const label = document.createElement("label");
  label.className = "lighting-toggle";
  const input = document.createElement("input");
  input.type = "checkbox";
  input.checked = checked;
  input.addEventListener("change", () => send_edit("set_lighting_field", {
    light_id, key, value: input.checked,
  }));
  label.append(input, document.createTextNode(label_text));
  container.append(label);
}

function append_lighting_card(container, light_id, title, light) {
  const card = document.createElement("article");
  card.className = "lighting-card";
  const heading = document.createElement("div");
  heading.className = "lighting-card-heading";
  const name = document.createElement("h4");
  name.textContent = title;
  heading.append(name);
  append_lighting_toggle(heading, "启用", light_id, "enabled", light.enabled);
  card.append(heading);
  if (light_id === "area") {
    const note = document.createElement("p");
    note.className = "lighting-description";
    note.textContent = "由四个等强点光源布置在矩形四角；矩形法向沿照射方向。";
    card.append(note);
  }
  const fields = document.createElement("div");
  fields.className = "sensor-field-grid";
  if (light_id === "point" || light_id === "area") {
    append_lighting_vector(fields, "位置", light.position_m, light_id, "position_m",
      ["X", "Y", "Z"], "m", { min: -100, max: 100, step: "0.01" });
    if (light_id === "area") {
      append_lighting_vector(fields, "矩形尺寸（宽、高）", light.size_m, light_id, "size_m",
        ["宽", "高"], "m", { min: 0.05, max: 20, step: "0.01" });
    }
    append_lighting_toggle(fields, "启用照射角度", light_id, "spot_enabled", light.spot_enabled);
    if (light.spot_enabled) {
      append_lighting_vector(fields, "照射方向（方位、俯仰）", light.direction_deg,
        light_id, "direction_deg", ["方位", "俯仰"], "°",
        [{ min: -180, max: 180, step: "1" }, { min: -90, max: 90, step: "1" }]);
      append_lighting_number(fields, "照射半角 (°)", light.cutoff_deg,
        light_id, "cutoff_deg", null, { min: 1, max: 90, step: "1" });
    }
  } else {
    append_lighting_vector(fields, "方向（方位、俯仰）", light.direction_deg,
      light_id, "direction_deg", ["方位", "俯仰"], "°",
      [{ min: -180, max: 180, step: "1" }, { min: -90, max: 90, step: "1" }]);
  }
  append_lighting_number(fields, "强度", light.intensity,
    light_id, "intensity", null, { min: 0, max: 1, step: "0.01" });
  append_lighting_vector(fields, "颜色 RGB", light.color_rgb, light_id, "color_rgb",
    ["R", "G", "B"], "0–1", { min: 0, max: 1, step: "0.01" });
  card.append(fields);
  container.append(card);
}

function render_lighting(lighting) {
  const container = get_element("lighting-fields");
  container.replaceChildren();
  if (!lighting) return;
  append_lighting_card(container, "point", "点光源", lighting.point);
  append_lighting_card(container, "natural", "自然光源（方向光）", lighting.natural);
  append_lighting_card(container, "area", "面光源（四点源矩形）", lighting.area);
}

function render_table(id, rows) {
  const table = get_element(id);
  if (table.rows.length === rows.length &&
      rows.every((values, index) => table.rows[index].cells.length === values.length)) {
    rows.forEach((values, index) => {
      values.forEach((value, cell_index) => {
        const cell = table.rows[index].cells[cell_index];
        if (cell.textContent !== String(value)) cell.textContent = value;
      });
    });
    return;
  }
  table.replaceChildren();
  for (const values of rows) {
    const row = table.insertRow();
    for (const value of values) row.insertCell().textContent = value;
  }
}

function render_pose_controls(human) {
  for (const side of ["left", "right"]) {
    render_fields(get_element(`${side}-joint-fields`),
      human.joint_fields.filter(field => field.side === side), "human_joint");
  }
  const center_joint_fields = human.joint_fields.filter(field => field.side === "center");
  get_element("center-joint-panel").hidden = center_joint_fields.length === 0;
  render_fields(get_element("center-joint-fields"), center_joint_fields, "human_joint");
  render_table("human-references", [
    ...human.reference_sites.map(site => [site.label, site.position_text, "—"]),
    ...human.joint_axes.map(joint => [joint.label, joint.anchor_text, joint.axis_text]),
  ]);
}

function render_segment_motion() {
  const motion = state.walk.segment_motion;
  const controls = get_element("walk-segment-controls");
  controls.hidden = !motion;
  if (!motion) return;
  const selector = get_element("walk-segment");
  render_options(selector, motion.rows.map(r => ({value: r.segment_id, label: r.label})));
  const row = motion.rows.find(r => state.editor && r.segment_index === state.editor.active_index) || motion.rows[0];
  selector.value = row ? row.segment_id : "";
  const scope = get_element("walk-segment-scope").value;
  const settings = row && row.scopes[scope];
  const fields = get_element("walk-segment-fields");
  fields.dataset.segmentId = selector.value;
  fields.dataset.scope = scope;
  render_fields(fields, settings ? settings.fields : [], "walk_segment_parameter");
  const individual = get_element("walk-individual-fields");
  individual.dataset.segmentId = selector.value;
  individual.dataset.scope = scope;
  render_fields(individual, settings?.individual_fields || [], "walk_individual");
  render_fields(get_element("walk-rate-fields"), motion.rate_fields, "walk_rate_limit");
  get_element("walk-segment-reset").disabled = !settings || !settings.overrides.length;
  const clock = row ? `步时 ${number_display.format(row.step_time_s)} s · 步速 ${number_display.format(row.predicted_speed_mps)} m/s` : "";
  show_feedback("walk-segment-clock", clock);
  const unmatched = motion.unmatched_segment_ids;
  show_feedback("walk-unmatched", unmatched.length ? `当前地形未匹配的已存路段参数 (${unmatched.length}) · ${unmatched.join("、")}` : "");
}

get_element("walk-segment").addEventListener("change", event => {
  const row = state.walk.segment_motion.rows.find(r => String(r.segment_id) === event.target.value);
  if (row) send_edit("select", {index: row.segment_index});
});
get_element("walk-segment-scope").addEventListener("change", render_segment_motion);
get_element("walk-segment-reset").addEventListener("click", () => {
  const fields = get_element("walk-segment-fields");
  send_panel_edit("walk_segment_reset", {segment_id: fields.dataset.segmentId, scope: fields.dataset.scope});
});

function update_record_button() {
  get_element("record-open").disabled = !state?.human.ready || state.walk.generating || !get_element("record-progress").hidden;
}

function render_human_panels() {
  const { human, walk } = state;
  render_options(human_selector, human.models, "仅查看地形");
  human_selector.value = human.active_model;
  human_selector.disabled = !state.editor;
  human_focus.hidden = !human.ready;
  human_focus.textContent = human.focus === "human" ? "地形全景" : "人体近景";
  human_focus.setAttribute("aria-pressed", String(human.focus === "human"));
  show_feedback("human-config", human.config_label);
  show_feedback("human-status", human.standing_text);
  get_element("human-settings").hidden = !human.ready;
  render_fields(get_element("human-geometry-fields"), human.geometry_fields, "human_geometry");
  render_fields(get_element("human-physical-fields"), human.physical_fields || [], "human_physical");
  render_pose_controls(human);
  show_feedback("walk-config", walk.config_label);
  get_element("walk-rate-note").textContent = walk.method_id === "recorded_course_pose" ? "该方法按路线规划步数，姿态求解采用 80 Hz。" : "";
  update_record_button();
  render_segment_motion();
  render_fields(get_element("walk-fields"), walk.fields, "walk_parameter");
  walk_generate.disabled = !walk.can_generate || walk.generating || generation_pending;
  const trajectory = walk.trajectory;
  const preflight = walk.preflight || {};
  show_feedback("walk-generation-status", preflight.status === "rejected" ? preflight.text : "", true);
  render_walk_playback(trajectory);
  const picker = get_element("trajectory-file");
  picker.replaceChildren(new Option("载入 NPZ…", ""), ...walk.trajectory_options.map(id => new Option(id.split("/").pop(), id)));
  picker.disabled = !human.ready;
  get_element("playback-speed").textContent = `${walk.playback_speed.toFixed(1)}×`;
  render_sensor_configuration(state.sensors);
  render_sensor_target_distances(state.sensor_target_distances);
  render_panel_configs();
  update_sensor_charts();
}

function render_panel_configs() {
  if (!state || !state.human || !state.walk || !state.sensors_config) return;
  const configs = {
    human: state.human.configs,
    walk: state.walk.configs,
    sensors: state.sensors_config,
  };
  for (const [panel, info] of Object.entries(configs)) {
    const controls = configurable_panels.querySelector(`[data-panel-controls="${panel}"]`);
    if (!controls) continue;
    const rename = controls.querySelector("[data-config-rename]");
    if (document.activeElement !== rename) rename.value = info.active || "";
    const select = controls.querySelector("[data-config-load]");
    const old_value = select.value;
    const entries = [new Option("加载…", "")];
    for (const config of info.configs) entries.push(new Option(config.label, config.id));
    select.replaceChildren(...entries);
    select.value = info.configs.some(config => config.id === old_value) ? old_value : "";
    select.disabled = file_busy || info.configs.length === 0;
    const active = Boolean(info.active);
    controls.querySelector('[data-config-operation="rename"]').disabled = file_busy || !info.can_rename;
    controls.querySelector('[data-config-operation="new"]').disabled = file_busy || !active;
    controls.querySelector('[data-config-operation="delete"]').disabled = file_busy || !info.can_delete;
    rename.disabled = file_busy || !active;
    const label = get_element(`${panel === "sensors" ? "sensor" : panel}-config`);
    if (label) {
      label.textContent = info.path || "";
      label.title = info.path || "";
    }
  }
}

function render_walk_playback(trajectory) {
  walk_play.disabled = !trajectory;
  walk_play.textContent = trajectory && trajectory.playing ? "暂停" : "播放";
  walk_seek.disabled = !trajectory;
  const time = get_element("walk-time");
  if (trajectory) {
    walk_seek.max = trajectory.duration_s;
    if (document.activeElement !== walk_seek) walk_seek.value = trajectory.time_s;
    const segment = trajectory.active_segment ? ` · ${trajectory.active_segment}` : "";
    time.textContent = `${trajectory.time_s.toFixed(2)} / ${trajectory.duration_s.toFixed(2)} s${segment}`;
  } else {
    time.textContent = "";
  }
}

function add_sensor_number(container, label, value, action_data, bounds = {}) {
  const wrapper = document.createElement("label");
  wrapper.className = "sensor-number";
  const title = document.createElement("span");
  title.textContent = label;
  const input = document.createElement("input");
  input.type = "number";
  input.step = bounds.step || "0.001";
  if (bounds.min != null) input.min = bounds.min;
  if (bounds.max != null) input.max = bounds.max;
  input.value = value;
  input.addEventListener("change", () => {
    const value_to_send = Number(input.value);
    send_edit("set_sensor_field", {
      ...action_data, value: value_to_send,
    });
  });
  wrapper.append(title, input);
  container.append(wrapper);
}

function add_sensor_vector(container, title, values, key, sensor_id, unit, bounds) {
  const group = document.createElement("fieldset");
  group.className = "sensor-vector";
  const legend = document.createElement("legend");
  legend.textContent = `${title} (${unit})`;
  group.append(legend);
  ["X", "Y", "Z"].forEach((axis_name, axis) => {
    add_sensor_number(group, axis_name, values[axis], { sensor_id, key, axis }, bounds);
  });
  container.append(group);
}

function render_sensor_configuration(sensors) {
  if (!sensors) return;
  const imu_labels = {
    right_thigh: "双侧大腿 IMU", right_shank: "双侧小腿 IMU", right_foot: "双侧足部 IMU",
    waist: "腰部 IMU",
  };
  const imu_cards = get_element("imu-sensors");
  imu_cards.replaceChildren();
  for (const sensor_id of Object.keys(imu_labels)) {
    const sensor = sensors.imus[sensor_id];
    const card = document.createElement("article");
    card.className = "sensor-card";
    const heading = document.createElement("h3");
    heading.textContent = imu_labels[sensor_id];
    card.append(heading);
    const fields = document.createElement("div");
    fields.className = "sensor-field-grid";
    if (sensor_id === "waist") {
      const binding = document.createElement("p");
      binding.className = "panel-message";
      binding.textContent = "与腰部 RGB 共用光心和朝向。X 向右，Y 向下，Z 向前。";
      card.append(binding);
    } else {
      add_sensor_vector(fields, "安装位移", sensor.position_m, "position_m", sensor_id, "m",
        { min: -1, max: 1, step: "0.001" });
      add_sensor_vector(fields, "安装姿态", sensor.euler_deg, "euler_deg", sensor_id, "°",
        { min: -180, max: 180, step: "0.1" });
    }
    add_sensor_number(fields, "采样频率 (Hz)", sensor.frequency_hz,
      { sensor_id, key: "frequency_hz" }, { min: 1, max: 500, step: "1", integer: true });
    card.append(fields);
    const channels = document.createElement("div");
    channels.className = "sensor-channels";
    for (const [key, label] of [["accelerometer", "加速度"], ["gyroscope", "角速度"], ["euler", "欧拉角"]]) {
      const choice = document.createElement("label");
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = sensor.channels[key];
      checkbox.addEventListener("change", () => send_edit("set_sensor_field", {
        sensor_id, key: "channels", channel: key, value: checkbox.checked,
      }));
      choice.append(checkbox, document.createTextNode(label));
      channels.append(choice);
    }
    card.append(channels);
    imu_cards.append(card);
  }

  const waist_distance = get_element("waist-aim-distance");
  waist_distance.value = sensors.waist.aim_distance_m;
  const waist_lateral = get_element("waist-aim-lateral");
  waist_lateral.value = sensors.waist.aim_lateral_m;
  const knee_distance = get_element("knee-aim-distance");
  knee_distance.value = sensors.knee.aim_distance_m;
  const knee_lateral = get_element("knee-aim-lateral");
  knee_lateral.value = sensors.knee.aim_lateral_m;
  for (const rig_id of ["waist", "knee"]) {
    render_camera_sensor_fields(rig_id, "rgb", sensors[rig_id].rgb);
    render_camera_sensor_fields(rig_id, "tof", sensors[rig_id].tof);
  }
}

function render_sensor_target_distances(readouts) {
  for (const rig_id of ["waist", "knee"]) {
    for (const sensor_id of ["rgb", "tof"]) {
      const output = get_element(`${rig_id}-${sensor_id}-target-distance`);
      const sensor = readouts && readouts.sensors && readouts.sensors[rig_id] && readouts.sensors[rig_id][sensor_id];
      if (!sensor) {
        output.textContent = "等待传感器姿态";
        continue;
      }
      const mode = sensor.aim_mode === "angle" ? "手动角度" :
        (rig_id === "waist" ? "初始路线地形目标 · 随躯干摆动" : "当前地形目标");
      if (!sensor.has_hit) {
        output.textContent = `${mode} · 当前视线未命中地形`;
        continue;
      }
      const signed = value => `${value >= 0 ? "+" : ""}${Number(value).toFixed(3)}`;
      output.textContent = [
        `${mode} · 落点距人体中线：水平 ${Number(sensor.horizontal_distance_m).toFixed(3)} m`,
        `前向 ${signed(sensor.forward_distance_m)} m`,
        `横向 ${signed(sensor.lateral_distance_m)} m`,
      ].join(" · ");
    }
  }
}

function render_camera_sensor_fields(rig_id, sensor_id, sensor) {
  const container = get_element(`${rig_id}-${sensor_id}-sensor-fields`);
  container.replaceChildren();
  const config_sensor_id = `${rig_id}_${sensor_id}`;
  add_sensor_vector(container, "相对基准位移", sensor.position_m, "position_m", config_sensor_id, "m",
    { min: -1, max: 1, step: "0.001" });
  const angle_label = sensor.aim_mode === "angle"
    ? "安装姿态角（角度输入）"
    : "安装姿态角（按当前目标计算）";
  add_sensor_vector(container, angle_label, sensor.euler_deg, "euler_deg", config_sensor_id, "°",
    { min: -180, max: 180, step: "0.1" });
  const label = document.createElement("label");
  label.className = "dimension-row";
  label.textContent = "瞄准方式";
  const mode = document.createElement("select");
  mode.setAttribute("aria-label", "瞄准方式");
  mode.append(new Option("按目标距离", "distance"), new Option("安装角度", "angle"));
  mode.value = sensor.aim_mode;
  mode.addEventListener("change", () => send_panel_edit("set_sensor_field",
    {sensor_id: config_sensor_id, key: "aim_mode", value: mode.value}));
  label.append(mode);
  container.append(label);
  if (sensor_id === "rgb") {
    const resolution = document.createElement("fieldset");
    resolution.className = "sensor-vector sensor-resolution";
    const legend = document.createElement("legend");
    legend.textContent = "分辨率 (px)";
    resolution.append(legend);
    const fixed_size = document.createElement("output");
    fixed_size.className = "sensor-resolution-value";
    fixed_size.textContent = "640 × 480";
    resolution.append(fixed_size);
    container.append(resolution);
  }
  add_sensor_number(container, "采样频率 (Hz)", sensor.frequency_hz,
    { sensor_id: config_sensor_id, key: "frequency_hz" }, { min: 1, max: 500, step: "1", integer: true });
}

function schedule_playback() {
  if (!(state.walk.trajectory && state.walk.trajectory.playing)) {
    playback_poll_started_at = null;
    return;
  }
  if (playback_poll !== null) return;
  const interval_ms = 1000 / Math.max(1, Number(state.rendering.frequency_hz) || 30);
  const elapsed_ms = playback_poll_started_at == null ? 0 : performance.now() - playback_poll_started_at;
  playback_poll = setTimeout(() => {
    enqueue(async () => {
      playback_poll = null;
      if (!(state.walk.trajectory && state.walk.trajectory.playing)) return;
      playback_poll_started_at = performance.now();
      try {
        const pose = get_element("human-panel").open ? 1 : 0;
        const playback = await fetch(`/api/playback?pose=${pose}`, { cache: "no-store" }).then(read_json_response);
        if (playback.workbench_revision !== state.workbench_revision || !playback.trajectory) {
          show_state(await fetch("/api/state", { cache: "no-store" }).then(read_json_response));
          return;
        }
        state.frame_revision = playback.frame_revision;
        state.walk.generating = playback.generating;
        walk_generate.disabled = !state.walk.can_generate || playback.generating || generation_pending;
        Object.assign(state.walk.trajectory, playback.trajectory);
        render_sensor_target_distances(playback.sensor_target_distances);
        if (playback.pose_controls) render_pose_controls(playback.pose_controls);
        render_walk_playback(state.walk.trajectory);
        update_preview().then(schedule_playback);
      } catch (error) {
        show_feedback("walk-feedback", error.message, true);
      }
    });
  }, Math.max(0, interval_ms - elapsed_ms));
}

function render_editor() {
  const editor = state.editor;
  const config_label = state.config_label || state.config_path;
  const active_name = state.config_name || config_label;
  current_config_name.textContent = active_name || "未加载";
  current_config_name.title = config_label || "";
  const preview_label = get_element("current-terrain");
  preview_label.hidden = !(editor && editor.segments.length);
  preview_label.textContent = editor ? `${editor.segments.length} 段直线路线` : "";
  render_frequency_input.disabled = !editor;
  if (!editor) {
    set_save_status("idle", "未加载配置");
    update_controls();
    return;
  }
  if (document.activeElement !== render_frequency_input) {
    render_frequency_input.value = state.rendering.frequency_hz;
  }
  const ground = editor.environment_ground;
  get_element("ground-enabled").checked = ground.enabled;
  get_element("ground-clearance").value = ground.clearance_m;
  render_options(get_element("ground-material"), state.materials.map(row => ({value: row.id, label: row.label || row.id})));
  get_element("ground-material").value = ground.material_id;
  render_options(add_terrain, editor.terrain_options, "＋ 新增地形");
  render_segments(editor);
  const origin_editor = get_element("course-position");
  origin_editor.hidden = !editor.origin_fields.length;
  render_fields(get_element("course-position-fields"), editor.origin_fields, "set_origin");
  get_element("dimension-editor").hidden = !editor.fields.length;
  render_fields(get_element("dimension-fields"), editor.fields, "set_field");
  render_boundaries(editor, state.materials);
  get_element("material-editor").hidden = editor.material_id == null;
  render_materials(state.materials, editor.material_id, state.material_categories);
  render_lighting(state.lighting);
  set_save_status("saved", "配置已同步");
  update_controls();
}

function update_preview() {
  render_requested = true;
  if (!render_task) {
    render_task = render_latest_preview().finally(() => { render_task = null; });
  }
  return render_task;
}

async function render_latest_preview() {
  while (render_requested) {
    render_requested = false;
    await render_current_preview();
  }
}

async function render_current_preview() {
  const editor = (state && state.editor);
  const trajectory = state && state.walk.trajectory;
  if (!trajectory) update_rgb_preview(null);
  if (!(editor && editor.has_preview)) {
    terrain_image.hidden = true;
    terrain_image.removeAttribute("src");
    if (previous_image_url) URL.revokeObjectURL(previous_image_url);
    previous_image_url = null;
    displayed_revision = null;
    const message = (editor && editor.preview_error) || (editor ? "新增地形后显示路线。" : "打开一个配置文件以查看地形。");
    show_preview_feedback(message, { error: Boolean((editor && editor.preview_error)) });
    return;
  }
  const revision = state.preview_revision;
  const frame = state.frame_revision || revision;
  if (displayed_revision === frame) {
    update_rgb_preview(trajectory);
    return;
  }
  try {
    if (!previous_image_url) show_preview_feedback("正在渲染", { busy: true });
    const query = new URLSearchParams({ revision, frame });
    const response = await fetch(`/api/render?${query}`, { cache: "no-store" });
    if (response.status === 409) return;
    if (!response.ok) await read_json_response(response);
    if (response.headers.get("X-TerraSense-Frame") !== frame) return;
    const image = await response.blob();
    if (state.preview_revision !== revision || (state.frame_revision || revision) !== frame) return;
    const image_url = URL.createObjectURL(image);
    terrain_image.src = image_url;
    terrain_image.dataset.frame = frame;
    terrain_image.hidden = false;
    if (previous_image_url) URL.revokeObjectURL(previous_image_url);
    previous_image_url = image_url;
    displayed_revision = frame;
    update_rgb_preview(trajectory);
    show_preview_feedback(state.editor.preview_error, { error: Boolean(state.editor.preview_error) });
  } catch (error) {
    if (state.preview_revision === revision) show_preview_feedback(error.message, { error: true });
  }
}

function show_state(next_state, camera_only = false) {
  state = next_state;
  if (camera_only) {
    displayed_revision = null;
    update_controls();
  }
  else {
    render_editor();
    render_human_panels();
  }
  update_preview().then(schedule_playback);
}

async function read_json_response(response) {
  const payload = await response.json();
  if (!response.ok) {
    const message = payload.error || `请求失败（${response.status}）`;
    const label = payload.walk_failure && payload.walk_failure.label;
    throw new Error(label ? `${label} · ${message}` : message);
  }
  return payload;
}

function post_json(url, data) {
  return fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  }).then(read_json_response);
}

function enqueue(work) {
  requests = requests.then(work);
  return requests;
}

function request_edit(action, data = {}) {
  return post_json("/api/edit", { action, editor_revision: state.preview_revision, ...data });
}

function restore_rejected_field(action, { key, value }) {
  const origin = action === "set_origin";
  const fields = origin ? state.editor.origin_fields : state.editor.fields;
  const descriptor = fields.find(field => field.key === key);
  const container = get_element(origin ? "course-position-fields" : "dimension-fields");
  const input = Array.from(container.querySelectorAll("input")).find(element => element.name === key);
  if (descriptor && input && input.value === value) input.value = descriptor.value;
}

function send_edit(action, data = {}) {
  return enqueue(async () => {
    if (!(state && state.editor)) return;
    const writes_config = action !== "select";
    if (writes_config) set_save_status("idle", "正在写入配置");
    try {
      const next = await request_edit(action, data);
      show_state(next);
      const error = (next.editor && next.editor.preview_error);
      show_feedback("form-feedback", error || "", Boolean(error));
      if (writes_config) set_save_status("saved", "已写入配置");
    } catch (error) {
      if (action === "set_field" || action === "set_origin") restore_rejected_field(action, data);
      if ((action === "set_rig_aim_distance" || action === "set_rig_aim_lateral") && state && state.sensors) {
        const field = action === "set_rig_aim_distance" ? "aim_distance_m" : "aim_lateral_m";
        const control = field === "aim_distance_m" ? "distance" : "lateral";
        const rig = state.sensors[data.rig_id];
        if (rig) get_element(`${data.rig_id}-aim-${control}`).value = rig[field];
      }
      show_feedback("form-feedback", error.message, true);
      if (writes_config) set_save_status("error", "配置更新失败");
    }
  });
}

function send_panel_edit(action, data = {}) {
  return enqueue(async () => {
    if (!state) return;
    if (action === "walk_generate") {
      if (generation_pending || state.walk.generating) return;
      generation_pending = true;
      walk_generate.disabled = true;
      walk_generation_progress.value = 0;
      walk_generation_progress_status.textContent = "准备路线 · 0% · 已用 0 秒 · 正在估算剩余时间";
      walk_generation_progress_region.hidden = false;
      poll_generation_status();
      show_feedback("walk-feedback", "正在生成行走轨迹…");
      finish_walk_generation(request_edit(action));
      return;
    }
    const feedback = action.startsWith("walk_") ? "walk-feedback" : "human-feedback";
    if (!generation_pending || feedback !== "walk-feedback") show_feedback(feedback);
    const writes = ["human_physical", "human_geometry", "walk_parameter", "walk_segment_parameter", "walk_segment_reset", "walk_individual", "walk_rate_limit"].includes(action);
    try {
      if (writes) set_save_status("idle", "正在写入配置");
      const response = await request_edit(action, data);
      show_state(response);
      if (writes) set_save_status("saved", "已写入配置");
      if (!generation_pending || feedback !== "walk-feedback") show_feedback(feedback);
    } catch (error) {
      if (document.activeElement.tagName === "INPUT") document.activeElement.blur();
      render_human_panels();
      if (writes) set_save_status("error", "配置更新失败");
      show_feedback(feedback, error.message, true);
    }
  });
}

function format_duration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  const whole_seconds = Math.ceil(seconds);
  const minutes = Math.floor(whole_seconds / 60);
  const remaining_seconds = whole_seconds % 60;
  const time = `${remaining_seconds}${LocalizedText.translate_text(" 秒")}`;
  return minutes ? `${minutes} ${LocalizedText.translate_text("分 ")}${time}` : time;
}

async function poll_generation_status() {
  if (!generation_pending) return;
  try {
    const status = await fetch("/api/generation-status", { cache: "no-store" }).then(read_json_response);
    if (!generation_pending) return;
    const percent = Math.max(Number(walk_generation_progress.value) || 0, Math.round(status.progress * 100));
    walk_generation_progress.value = percent;
    const elapsed = format_duration(status.elapsed_s);
    const remaining = status.remaining_s == null
      ? "正在估算剩余时间"
      : `预计剩余 ${format_duration(status.remaining_s)}`;
    walk_generation_progress_status.textContent = `${status.phase || "正在生成"} · ${percent}% · 已用 ${elapsed} · ${remaining}`;
  } catch (_error) {
    // A failed status poll leaves the generation request and its current progress visible.
  }
  if (generation_pending) generation_poll = setTimeout(poll_generation_status, 500);
}

async function finish_walk_generation(request) {
  let failure = null;
  try {
    await request;
  } catch (error) {
    failure = error;
  }
  enqueue(async () => {
    generation_pending = false;
    if (generation_poll !== null) {
      clearTimeout(generation_poll);
      generation_poll = null;
    }
    walk_generation_progress_region.hidden = true;
    try {
      show_state(await fetch("/api/state", { cache: "no-store" }).then(read_json_response));
    } catch (error) {
      if (!failure) failure = error;
      render_human_panels();
    }
    show_feedback("walk-feedback", failure ? failure.message : "", Boolean(failure));
  });
}

function set_config_dropdown(open) {
  config_dropdown.hidden = !open;
  load_button.setAttribute("aria-expanded", String(open));
}

async function show_config_dropdown() {
  if (!config_dropdown.hidden) {
    set_config_dropdown(false);
    return;
  }
  show_feedback("config-feedback");
  const status = document.createElement("p");
  status.className = "feedback";
  status.textContent = "正在读取配置文件…";
  config_dropdown.replaceChildren(status);
  set_config_dropdown(true);
  try {
    const { configs } = await fetch("/api/configs", { cache: "no-store" }).then(read_json_response);
    if (!configs.length) {
      status.textContent = "配置目录为空。";
      return;
    }
    config_dropdown.replaceChildren();
    for (const { path, label } of configs) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "small-button config-option";
      button.textContent = label;
      button.dataset.configPath = path;
      button.setAttribute("aria-current", String(Boolean(state && state.config_label === label)));
      button.addEventListener("click", () => change_config("open", { path }));
      config_dropdown.append(button);
    }
    update_controls();
  } catch (error) {
    set_config_dropdown(false);
    show_feedback("config-feedback", error.message, true);
  }
}

function change_config(action, data = {}) {
  return enqueue(async () => {
    const feedback_id = action === "create" ? "create-config-feedback" : "config-feedback";
    file_busy = true;
    set_config_dropdown(false);
    show_feedback(feedback_id);
    update_controls();
    try {
      const next = action === "reload" ? await request_edit("reload") : await post_json(`/api/${action}`, data);
      show_state(next);
      if (action === "create") config_dialog.close();
      const messages = { create: "配置已创建。", delete: "配置已移入回收目录。" };
      show_feedback("config-feedback", messages[action]);
      show_feedback("form-feedback");
    } catch (error) {
      show_feedback(feedback_id, error.message, true);
    } finally {
      file_busy = false;
      update_controls();
    }
  });
}

function change_panel_config(panel, operation, values = {}) {
  return enqueue(async () => {
    file_busy = true;
    show_feedback(`${panel === "human" ? "human" : panel === "walk" ? "walk" : "sensor"}-feedback`);
    render_panel_configs();
    update_controls();
    try {
      const response = await post_json("/api/panel-config", {
        panel, operation, editor_revision: state.preview_revision, ...values,
      });
      show_state(response);
      const message = {
        new: "配置已新建。", load: "配置已加载。", rename: "配置已重命名。", delete: "配置已移入回收目录。",
      }[operation];
      const feedback_id = panel === "human" ? "human-feedback" : panel === "walk" ? "walk-feedback" : "sensor-feedback";
      show_feedback(feedback_id, message);
    } catch (error) {
      const feedback_id = panel === "human" ? "human-feedback" : panel === "walk" ? "walk-feedback" : "sensor-feedback";
      show_feedback(feedback_id, error.message, true);
      show_state(await fetch("/api/state", { cache: "no-store" }).then(read_json_response).catch(() => state));
    } finally {
      file_busy = false;
      render_panel_configs();
      update_controls();
    }
  });
}

function restore_panel_order() {
  try {
    const saved = JSON.parse(localStorage.getItem("terrasense-panel-order") || "[]");
    for (const panel of saved) {
      const element = configurable_panels.querySelector(`[data-panel="${panel}"]`);
      if (element) configurable_panels.append(element);
    }
  } catch {
    localStorage.removeItem("terrasense-panel-order");
  }
}

function save_panel_order() {
  localStorage.setItem("terrasense-panel-order", JSON.stringify(
    Array.from(configurable_panels.querySelectorAll(":scope > [data-panel]"), panel => panel.dataset.panel),
  ));
}

function change_camera(operation, data = {}) {
  if (!(state && state.editor && state.editor.has_preview) || (camera_request && ["orbit", "pan", "zoom"].includes(operation))) return;
  camera_request = true;
  enqueue(async () => {
    try {
      const next = await request_edit("camera", { operation, ...data });
      show_state(next, true);
    } catch (error) {
      show_preview_feedback(error.message, { error: true });
    } finally {
      camera_request = false;
    }
  });
}

viewport.addEventListener("pointerdown", (event) => {
  if (!(state && state.editor && state.editor.has_preview) || dragging || ![0, 1, 2].includes(event.button)) return;
  event.preventDefault();
  viewport.focus({ preventScroll: true });
  dragging = { id: event.pointerId, pan: event.button !== 0 };
  viewport.setPointerCapture(event.pointerId);
  viewport.dataset.dragging = "true";
});
viewport.addEventListener("pointermove", (event) => {
  if ((!dragging || dragging.id !== event.pointerId) || (!event.movementX && !event.movementY)) return;
  change_camera(dragging.pan || event.shiftKey ? "pan" : "orbit", {
    dx: event.movementX, dy: event.movementY, viewport_width_px: viewport.clientWidth,
  });
});
function finish_drag(event) {
  if ((!dragging || dragging.id !== event.pointerId)) return;
  dragging = null;
  viewport.dataset.dragging = "false";
}
viewport.addEventListener("pointerup", finish_drag);
viewport.addEventListener("pointercancel", finish_drag);
viewport.addEventListener("lostpointercapture", finish_drag);
viewport.addEventListener("contextmenu", (event) => event.preventDefault());
viewport.addEventListener("wheel", (event) => {
  if (!(state && state.editor && state.editor.has_preview)) return;
  event.preventDefault();
  change_camera("zoom", { delta: event.deltaY });
}, { passive: false });
viewport.addEventListener("keydown", (event) => {
  if (!(state && state.editor && state.editor.has_preview)) return;
  if (event.key === "Home") {
    event.preventDefault();
    change_camera("reset");
  } else if (event.ctrlKey && (event.key === "ArrowUp" || event.key === "ArrowDown")) {
    return;
  } else if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) {
    event.preventDefault();
    change_camera("key", { key: event.key, shift: event.shiftKey, viewport_width_px: viewport.clientWidth });
  }
});
for (const button of camera_buttons) {
  button.addEventListener("click", () => change_camera("preset", { preset: button.dataset.camera }));
}
reset_button.addEventListener("click", () => change_camera("reset"));
get_element("trajectory-file").addEventListener("change", event => {
  if (event.target.value) send_panel_edit("trajectory_load", {trajectory: event.target.value});
});
for (const [id, key] of [["ground-enabled","enabled"], ["ground-clearance","clearance_m"], ["ground-material","material_id"]]) {
  get_element(id).addEventListener("change", ({target}) => send_edit("set_environment_ground",
    {key, value: key === "enabled" ? target.checked : target.value}));
}
add_terrain.addEventListener("change", () => {
  if (add_terrain.value) send_edit("add", {terrain: add_terrain.value});
  add_terrain.value = "";
});
move_up.addEventListener("click", () => send_edit("move", {direction: "up"}));
move_down.addEventListener("click", () => send_edit("move", {direction: "down"}));
remove_segment.addEventListener("click", () => send_edit("remove"));
material_category_select.addEventListener("change", () => {
  selected_material_category = material_category_select.value;
  if (state && state.editor) render_materials(
    state.materials, state.editor.material_id, state.material_categories,
  );
});
scene_form.addEventListener("submit", (event) => event.preventDefault());
reload_button.addEventListener("click", () => change_config("reload"));
delete_button.addEventListener("click", () => {
  if (delete_button.disabled) return;
  if (window.confirm(`将配置「${current_config_name.textContent}」移入回收目录？`)) {
    change_config("delete", { revision: state.revision });
  }
});
load_button.addEventListener("click", show_config_dropdown);
config_controls.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !config_dropdown.hidden) {
    event.preventDefault();
    set_config_dropdown(false);
    load_button.focus();
  }
});
document.addEventListener("pointerdown", (event) => {
  if (!config_controls.contains(event.target)) set_config_dropdown(false);
});
create_button.addEventListener("click", () => {
  pending_panel_config = null;
  set_config_dropdown(false);
  config_create_form.reset();
  get_element("config-create-heading").textContent = "新建地形配置";
  confirm_create.textContent = "创建";
  show_feedback("create-config-feedback");
  config_dialog.showModal();
});
cancel_create.addEventListener("click", () => { pending_panel_config = null; config_dialog.close(); });
config_dialog.addEventListener("cancel", (event) => {
  if (file_busy) event.preventDefault();
  else pending_panel_config = null;
});
config_name.addEventListener("input", () => show_feedback("create-config-feedback"));
config_create_form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (pending_panel_config) {
    const panel = pending_panel_config;
    change_panel_config(panel, "new", { name: config_name.value });
    pending_panel_config = null;
    config_dialog.close();
  } else {
    change_config("create", { name: config_name.value });
  }
});

for (const controls of configurable_panels.querySelectorAll("[data-panel-controls]")) {
  controls.addEventListener("click", event => {
    event.stopPropagation();
    if (event.target.closest("button")) event.preventDefault();
  });
  controls.addEventListener("pointerdown", event => event.stopPropagation());
  controls.addEventListener("keydown", event => event.stopPropagation());
  const panel = controls.dataset.panelControls;
  controls.querySelector("[data-config-operation='new']").addEventListener("click", () => {
    pending_panel_config = panel;
    config_create_form.reset();
    get_element("config-create-heading").textContent = `新建${panel === "human" ? "人体模型" : panel === "walk" ? "行走参数" : "传感器佩戴"}配置`;
    confirm_create.textContent = "创建";
    show_feedback("create-config-feedback");
    config_dialog.showModal();
  });
  controls.querySelector("[data-config-operation='rename']").addEventListener("click", () => {
    const value = controls.querySelector("[data-config-rename]").value;
    change_panel_config(panel, "rename", { name: value });
  });
  controls.querySelector("[data-config-operation='delete']").addEventListener("click", () => {
    const active = panel === "human" ? state.human.configs.active
      : panel === "walk" ? state.walk.configs.active : state.sensors_config.active;
    if (window.confirm(`将「${active}」配置移入回收目录？`)) change_panel_config(panel, "delete");
  });
  controls.querySelector("[data-config-load]").addEventListener("change", event => {
    const config_id = event.currentTarget.value;
    event.currentTarget.value = "";
    if (config_id) change_panel_config(panel, "load", { config_id });
  });
  const rename = controls.querySelector("[data-config-rename]");
  rename.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      controls.querySelector("[data-config-operation='rename']").click();
    }
  });
}

restore_panel_order();
for (const handle of configurable_panels.querySelectorAll("[data-panel-drag]")) {
  handle.addEventListener("pointerdown", event => event.stopPropagation());
  handle.addEventListener("dragstart", event => {
    dragged_panel = configurable_panels.querySelector(`[data-panel="${handle.dataset.panelDrag}"]`);
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData("text/plain", handle.dataset.panelDrag);
  });
  handle.addEventListener("dragend", () => {
    dragged_panel = null;
    save_panel_order();
    for (const panel of configurable_panels.querySelectorAll("[data-panel]")) panel.classList.remove("is-drag-target");
  });
}
configurable_panels.addEventListener("dragover", event => {
  const target = event.target.closest("[data-panel]");
  if (!dragged_panel || !target || target === dragged_panel) return;
  event.preventDefault();
  const bounds = target.getBoundingClientRect();
  const before = event.clientY < bounds.top + bounds.height / 2;
  configurable_panels.insertBefore(dragged_panel, before ? target : target.nextElementSibling);
  target.classList.add("is-drag-target");
});
configurable_panels.addEventListener("drop", event => event.preventDefault());

human_selector.addEventListener("change", () => send_panel_edit("human_load", { model_id: human_selector.value }));
human_focus.addEventListener("click", () => send_panel_edit("human_focus", {
  focus: state.human.focus === "human" ? "terrain" : "human",
}));
get_element("reset-human").addEventListener("click", () => send_panel_edit("human_reset"));
walk_generate.addEventListener("click", () => send_panel_edit("walk_generate"));
walk_play.addEventListener("click", () => send_panel_edit(state.walk.trajectory.playing ? "walk_pause" : "walk_play"));
walk_seek.addEventListener("change", () => send_panel_edit("walk_seek", { time_s: walk_seek.value }));
render_frequency_input.addEventListener("change", () => send_edit("set_render_frequency", {
  value: Number(render_frequency_input.value),
}));
get_element("waist-aim-distance").addEventListener("change", event => send_edit("set_rig_aim_distance", {
  rig_id: "waist", value: Number(event.currentTarget.value),
}));
get_element("waist-aim-lateral").addEventListener("change", event => send_edit("set_rig_aim_lateral", {
  rig_id: "waist", value: Number(event.currentTarget.value),
}));
get_element("knee-aim-distance").addEventListener("change", event => send_edit("set_rig_aim_distance", {
  rig_id: "knee", value: Number(event.currentTarget.value),
}));
get_element("knee-aim-lateral").addEventListener("change", event => send_edit("set_rig_aim_lateral", {
  rig_id: "knee", value: Number(event.currentTarget.value),
}));
document.addEventListener("keydown", (event) => {
  const target = event.target;
  if (target instanceof HTMLElement && (target.isContentEditable ||
      target.matches("input, select, textarea, button"))) return;
  if (event.code === "Space" && !event.ctrlKey && !event.altKey && !event.metaKey) {
    if (!state || !state.walk.trajectory) return;
    event.preventDefault();
    send_panel_edit(state.walk.trajectory.playing ? "walk_pause" : "walk_play");
  } else if (event.ctrlKey && !event.altKey && !event.metaKey &&
      (event.key === "ArrowUp" || event.key === "ArrowDown")) {
    if (!state || !state.walk.trajectory) return;
    event.preventDefault();
    const delta = event.key === "ArrowUp" ? 0.1 : -0.1;
    const speed = Math.min(3, Math.max(0.1, state.walk.playback_speed + delta));
    send_panel_edit("walk_playback_speed", { value: Number(speed.toFixed(1)) });
  }
});
async function start_editor() {
  try {
    const next = await fetch("/api/state", { cache: "no-store" }).then(read_json_response);
    show_state(next);
  } catch (error) {
    show_feedback("config-feedback", error.message, true);
    show_preview_feedback("加载配置后显示地形。", { error: true });
    set_save_status("error", "配置读取失败");
  } finally {
    initialized = true;
    update_controls();
  }
}
start_editor();
