/* SPDX-License-Identifier: Apache-2.0 */
// The landing's dynamic pieces: the search over the site's index and the reveals.
// The hero canvas is design/volume-hero.js, mounted from index.html.
// No dependency. The index below is written by hand: a page or a tool added to the site is added to it.

// ---- search: the site's pages, the documentation's, the tools and the apps, filtered as you type ----
var INDEX = [{"k":"page","t":"KonfAI","d":"KonfAI: a declarative medical-imaging execution engine, its published apps, its MCP server, Scout and Studio.","u":"index.html"},{"k":"page","t":"KonfAI Apps","d":"The published apps: choose a method, then run it on your images, in the browser, a terminal or 3D Slicer.","u":"apps.html"},{"k":"page","t":"Privacy and use","d":"Privacy: where your images go, what the browser keeps, cookies. Research software, not a medical device, not for clinical use.","u":"edge.html#privacy"},{"k":"page","t":"KonfAI Scout","d":"An agent that inspects a segmentation, registration or synthesis result and reports localised defects with evidence.","u":"scout.html"},{"k":"page","t":"KonfAI Studio","d":"A chat web UI over the KonfAI MCP server: inspect, train, predict, evaluate, compare and view from one conversation.","u":"studio.html"},{"k":"docs","t":"The big picture","d":"The map: the life of a method, the engine in four ideas, what is built on it.","u":"https://konfai.readthedocs.io/en/latest/overview.html"},{"k":"docs","t":"Installation","d":"Install KonfAI, its image readers and its extras.","u":"https://konfai.readthedocs.io/en/latest/getting-started/installation.html"},{"k":"docs","t":"Quickstart","d":"Train, predict and evaluate a first segmentation on one CPU.","u":"https://konfai.readthedocs.io/en/latest/quickstart.html"},{"k":"docs","t":"Configuration","d":"One YAML per workflow: roots, dataset, groups, transforms, patches, models.","u":"https://konfai.readthedocs.io/en/latest/config_guide/index.html"},{"k":"docs","t":"CLI reference","d":"TRAIN, RESUME, PREDICTION, EVALUATION, TRANSFORM and every option.","u":"https://konfai.readthedocs.io/en/latest/reference/cli.html"},{"k":"docs","t":"Storage formats","d":"The layout KonfAI reads and the formats it reads by region.","u":"https://konfai.readthedocs.io/en/latest/reference/components/storage-backends.html"},{"k":"docs","t":"Prepare a dataset","d":"Resample, convert or combine a cohort with TRANSFORM.","u":"https://konfai.readthedocs.io/en/latest/usage/making-data.html"},{"k":"docs","t":"Working out of core","d":"Images larger than memory: what streams and what to tune.","u":"https://konfai.readthedocs.io/en/latest/usage/large-images.html"},{"k":"docs","t":"Run a published app","d":"Published bundles, Hugging Face, the one-line CLI, 3D Slicer.","u":"https://konfai.readthedocs.io/en/latest/usage/apps.html"},{"k":"docs","t":"Register two images","d":"IMPACT-Reg presets for a fixed and a moving image.","u":"https://konfai.readthedocs.io/en/latest/usage/registration.html"},{"k":"docs","t":"MCP server","d":"Connect your assistant (Claude, Codex, Cursor) and let it drive KonfAI.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html"},{"k":"docs","t":"Use KonfAI Studio","d":"A chat in your browser that runs your experiments.","u":"https://konfai.readthedocs.io/en/latest/usage/studio.html"},{"k":"docs","t":"Inspect a result with Scout","d":"A visual inspector of results: install it, read its report.","u":"https://konfai.readthedocs.io/en/latest/usage/scout.html"},{"k":"page","t":"FidLab","d":"FidLab: an agent that improves a medical-imaging method, judged by FidOpt. Under construction.","u":"fidlab.html"},{"k":"page","t":"KonfAI Edge","d":"The engine that runs KonfAI apps in a browser tab with no server, and how to embed one in a web page.","u":"edge.html"},{"k":"page","t":"FidOpt","d":"The benchmark: registration, segmentation and synthesis methods scored on public datasets by the same rules.","u":"https://fidopt.io/"},{"k":"tool","t":"describe_konfai_capabilities","d":"What KonfAI can do and which tool to reach for: the four workflows, the component kinds, the extension model, which actions are safe and which destroy data.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"list_components","d":"Built-in KonfAI components of one kind (model, loss, metric, transform, augmentation, scheduler, ...): name, where it goes in the YAML, the classpath to inspect.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"inspect_object_signature","d":"Signature, defaults, doc and contract hints of any configurable classpath: built-in, local File:Class, external package.module:Class, or a declarative .yml model (its hyperparameters, loss-attachable leaves and how to adapt it, with the file's content: no read_file needed).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"describe_config_schema","d":"Top-level schema of a workflow config (train, prediction, evaluation, transform), generated from KonfAI's own classes: each field's literal yaml_key, type, default, whether required, and the classpath to drill into with inspect_object_signature.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"describe_extension_points","d":"How to add a component of a kind (loss, metric, model, transform, augmentation, scheduler, pretrained model): the base class, the required methods, the YAML reference syntaxes (builtin, File:Class, package.module:Class) and the gotcha.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"check_component","d":"Pre-flight a component before wiring it into a config.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"inspect_dataset","d":"Groups, entry hints, ambiguities and sampled statistics (shapes channel-first) of one dataset root (include_stats=False for a fast structure scan, groups=[one] for focused statistics).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_file","d":"Read a bounded text range of one file.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"preview_volume","d":"One slice of a volume as a PNG (any SimpleITK-readable file), windowed between the 1st and 99th percentile and downsampled, for a visual check of a case or a prediction; the plane's min, max, mean and unique values come with it (a black image is a constant plane).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"prepare_dataset_aliases","d":"Copy, symlink or move dataset files under new group names when the content is right but the filenames do not match the intended config.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"design_config_strategy","d":"A config-writing plan from the task, the dataset root(s), the group roles and the modeling intent: dataset summary, config plan, customisation options, unresolved questions, compatible example templates.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"initialize_session","d":"Create or reset the current session workspace, optionally seeded from an example template (read_file('templates://list') lists them; include_support_files=True copies its local .py).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"write_workflow_config","d":"Write one workflow YAML (train, prediction, evaluation, transform) into the session and check it against KonfAI's schema: schema_errors lists every mistake with the nearest valid key; the file is written either way.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"write_session_file","d":"Write one support file into the current session (Model.py, Loss.py, a transform, a manifest).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"check_config","d":"Check the session's workflow config.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"summarize_session","d":"One compact snapshot of the current session: readiness, jobs, metric summaries, and on request the leaderboard, a log tail and a config validation.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"leaderboard","d":"Ranked metrics across the session's completed runs, one metric and split, direction-aware, with the available metrics and splits.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"get_run_metrics","d":"Full evaluation metrics (per-case values and aggregates) of one run or app trial, from Evaluations/<run>/Metric_<split>.json.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"compare_runs","d":"Two runs metric by metric on aligned cases: means, per-case deltas, a direction-aware winner (loss-like metrics count lower as better).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"diff_run_configs","d":"Unified diff of the exact configs two jobs ran with, from their immutable launch-time snapshots.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"describe_model_outputs","d":"The addressable module paths of the session config's networks: the exact keys outputs_criterions and outputs_dataset accept (terminal=true marks output heads).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_training_curves","d":"A run's training curves (scalars over iterations) from its TensorBoard event files, downsampled to max_points.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_train","d":"Launch a training job from the session Config.yml (after check_config).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_resume","d":"Resume a training from a checkpoint (model, optimizer, scheduler and counters restored), or warm-start a fine-tune with weights_only=True (weights only; prefer fine_tune_app for an app used as published).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_prediction","d":"Launch a prediction job from the session Prediction.yml with a checkpoint of the session (models picks which).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_evaluation","d":"Launch an evaluation job from the session Evaluation.yml on existing predictions.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_transform","d":"Batch-process a dataset with the session Transform.yml chain: read, transform, write.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_batch","d":"Run several training configs sequentially server-side (a sweep, fold training), blocking until the batch ends, with per-run outcomes.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"generate_folds","d":"Split a dataset into K cross-validation folds: one case-list file per fold in the session, plus the subset stanzas to paste into each config ('folds/fold_0.txt' keeps those cases, '~file' the others).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"get_job_status","d":"The state of one job (job_id) or of every job of the session (no job_id).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"cancel_job","d":"Stop a running job: requests cancellation and waits briefly for a clean shutdown.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"control_training","d":"Steer a RUNNING training without restarting it: lr and it_validation are applied at its next poll boundary and recorded in the run's config snapshot; validate_now=True runs a validation pass at the next iteration.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_live_metrics","d":"Parsed runtime metrics of a running or finished training (latest snapshot, recent entries, per-stage summaries) instead of raw log lines.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_job_log","d":"A job's console or runtime log: the last max_lines, or the lines matching a regex, to find the traceback.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"list_apps","d":"Published KonfAI apps from the catalogue (shipped, workspace file, KONFAI_MCP_APP_CATALOG), HuggingFace repos expanded.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"describe_app","d":"One app's manifest: description, input and output modalities, inference, evaluation and uncertainty capabilities, checkpoints, terminology.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_app","d":"Run a published app as published on the user's data: action infer, evaluate (the app's own Evaluation.yml against gt), uncertainty, or pipeline (all three).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fine_tune_app","d":"Fine-tune a published app's checkpoint on the user's dataset without authoring a config (epochs, it_validation, lr, batch_size as parameters; set_parameters for the model's tunables), as a tracked job that writes a runnable app bundle to output.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fetch_app","d":"Bring a published app into the session.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"package_app_from_session","d":"Package a model trained in this session into a runnable app bundle (app.json, config, checkpoint, optional Model.py, requirements, support_files, ONNX export) that describe_app and run_app consume.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"app_sources","d":"Edit the workspace app catalogue that list_apps merges: action 'add' persists an app path or HuggingFace repo across sessions, 'remove' drops it.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_registration_evaluate","d":"Score a registration against what the pair has: labels (Dice), landmarks (TRE in mm, fixed points pushed through the transform), same-modality images (MAE), and a field's folded-voxel fraction.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"run_scout_inspection","d":"Have KonfAI Scout inspect one result visually (segmentation, registration or synthesis): a vision model looks at slices, zooms and overlays, measures regions with KonfAI Eval and reports localised defects with evidence, as a tracked job under Scout/<name>.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"read_scout_report","d":"A finished Scout inspection by name: verdict, observations (kind, defect, severity, confidence, box in mm, cited views and measurements), measurements, views, usage, budget; no image bytes.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fidopt_catalog","d":"FidOpt's benchmark catalogue through its own code: one line per dataset (task, anatomy, modalities, cases; task= and anatomy= narrow it) and the methods of the task; with dataset=<name>, that dataset's descriptor (cases, truth, labels, licence) and the methods of its task.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fidopt_table","d":"A FidOpt dataset's board (fidopt table --json): one line per method and machine, published scores and local rows.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"fidopt_run","d":"Launch one FidOpt operation as a tracked job: check, run or tune a method on a dataset's cases (only the operations KONFAI_MCP_FIDOPT_ALLOWED permits); scout='PROVIDER[:MODEL]' adds Scout's inspection of the scored outputs.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"session","d":"Manage session workspaces: action 'list' (says whether a host pinned the session); 'create' (name; switches to it; from_example seeds it in the same call, else the workspace is empty until initialize_session); 'switch' (name); 'delete' (the current one; force cancels its jobs); 'import' (adopt an on-disk KonfAI experiment from source_dir: its configs and code, its artifacts linked, copied or left out).","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"export_run_record","d":"The reproducibility record of one run in one payload: the job manifest (command, devices, environment with package versions), the launch-time config snapshots, the resolved config, every split's metrics and a log tail.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"},{"k":"tool","t":"delete_run","d":"Delete one run's outputs of a kind (train: its Statistics and Checkpoints; prediction, evaluation, uncertainty: its folder; transform: its plan and log only), jailed to the session.","u":"https://konfai.readthedocs.io/en/latest/usage/mcp.html#tool-surface-at-a-glance"}];
var input = document.getElementById("q"), box = document.getElementById("results");
if (input && box) {
  // a combobox over the listbox: the input keeps focus, aria-activedescendant names the option the arrows select
  input.setAttribute("role", "combobox"); input.setAttribute("aria-autocomplete", "list");
  var sel = -1, hits = [];
  function open(on) { box.classList.toggle("on", on); input.setAttribute("aria-expanded", on ? "true" : "false"); }
  function render(q) {
    q = q.trim().toLowerCase();
    box.innerHTML = ""; sel = -1; hits = []; mark();
    if (!q) { open(false); return; }
    hits = INDEX.filter(function (e) { return (e.t + " " + e.d).toLowerCase().includes(q); }).slice(0, 8);
    if (!hits.length) { box.innerHTML = '<div class="none">Nothing matches.</div>'; open(true); return; }
    hits.forEach(function (e, i) {
      var a = document.createElement("a"); a.href = e.u; a.setAttribute("role", "option"); a.id = "hit-" + i;
      var k = document.createElement("span"); k.className = "k"; k.textContent = e.k;
      var t = document.createElement("span"); t.className = "t"; t.textContent = e.t;
      var d = document.createElement("span"); d.className = "d"; d.textContent = e.d;
      t.appendChild(d); a.appendChild(k); a.appendChild(t); box.appendChild(a);
    });
    open(true);
  }
  function mark() {
    for (var i = 0; i < box.children.length; i++) box.children[i].setAttribute("aria-selected", i === sel ? "true" : "false");
    if (sel >= 0) input.setAttribute("aria-activedescendant", "hit-" + sel); else input.removeAttribute("aria-activedescendant");
  }
  input.addEventListener("input", function () { render(input.value); });
  input.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") { open(false); input.blur(); }
    else if (ev.key === "ArrowDown" && hits.length) { ev.preventDefault(); sel = (sel + 1) % hits.length; mark(); }
    else if (ev.key === "ArrowUp" && hits.length) { ev.preventDefault(); sel = (sel - 1 + hits.length) % hits.length; mark(); }
    else if (ev.key === "Enter" && hits.length) { leave(hits[Math.max(sel, 0)].u); }
  });
  document.addEventListener("click", function (ev) { if (!box.contains(ev.target) && ev.target !== input) open(false); });
  input.addEventListener("focus", function () { // the apps, as Hugging Face lists them, after the pages
    hub().then(function (models) { return Promise.all(models.filter(ours).map(appsOf)); }).then(function (lists) {
      INDEX.splice(INDEX.findIndex(function (e) { return e.k !== "page"; }), 0, ...lists.flat().map(function (app) { return { k: "app", t: called(app), d: about(app), u: address(app, "inference") }; }));
      if (input.value) render(input.value);
    }).catch(function () {});
  }, { once: true });
}

// ---- motion: a block rises as it scrolls into view (components.css .k-reveal); a figure counts up once ----
var still = matchMedia("(prefers-reduced-motion: reduce)").matches, blocks = document.querySelectorAll(".k-reveal");
function count(el) {
  var raw = el.getAttribute("data-count"), end = parseFloat(raw), digits = (raw.split(".")[1] || "").length, t0 = performance.now();
  (function tick(now) {
    var k = Math.min(1, (now - t0) / 900), e = 1 - Math.pow(1 - k, 3);
    el.textContent = (end * e).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
    if (k < 1) requestAnimationFrame(tick);
  })(t0);
}
if (still) { blocks.forEach(function (b) { b.classList.add("in"); }); }
else {
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (!e.isIntersecting) return;
      var el = e.target, i = el.parentNode ? [...el.parentNode.children].indexOf(el) : 0;
      el.style.transitionDelay = (i % 3) * 60 + "ms"; el.classList.add("in"); io.unobserve(el);
      el.querySelectorAll("[data-count]").forEach(count);
    });
  }, { rootMargin: "0px 0px -8% 0px" });
  blocks.forEach(function (b) { io.observe(b); });
}

// ---- the loop: a pulse walks the stages, goes back once from the score to the engine through FidLab, then on to ship ----
var map = document.getElementById("loopmap");
if (map) {
  var stages = map.querySelectorAll(".stage"), back = map.querySelector(".back"),
    pulse = map.querySelector(".pulse"), trail = map.querySelector(".trail");
  var LAB = 5, SEQ = [0, 1, 2, 3, 4, LAB, 1, 2, 3, 4, 6], at = 0, last = 0, timer = 0, seen = false;
  var centre = function (k) {
    var n = stages[k].querySelector(".node").getBoundingClientRect(), m = map.getBoundingClientRect();
    return [n.left + n.width / 2 - m.left, n.top + n.height / 2 - m.top];
  };
  var show = function (k) { // the pulse on stage k, the trail from the first stage to it, along the rail's axis
    var p = centre(k), o = centre(0), e = centre(stages.length - 1);
    var down = Math.abs(e[1] - o[1]) > Math.abs(e[0] - o[0]); // the rail's axis: a node that leaves "on" reads a few pixels off
    last = k;
    pulse.style.transform = "translate(" + p[0] + "px," + p[1] + "px)";
    pulse.style.setProperty("--pulse", getComputedStyle(stages[k]).getPropertyValue("--k-hue"));
    trail.style.left = o[0] - (down ? 1 : 0) + "px"; trail.style.top = o[1] - (down ? 0 : 1) + "px";
    // The trail spans the rail once and is scaled to the stage: a length that animates would lay the page out again.
    trail.style.width = down ? "2px" : e[0] - o[0] + "px"; trail.style.height = down ? e[1] - o[1] + "px" : "2px";
    trail.style.transform = down ? "scaleY(" + (p[1] - o[1]) / (e[1] - o[1]) + ")" : "scaleX(" + (p[0] - o[0]) / (e[0] - o[0]) + ")";
  };
  var step = function () {
    var k = SEQ[at];
    if (at === 0) stages.forEach(function (x) { x.classList.remove("seen"); });
    stages.forEach(function (x) { x.classList.remove("on"); });
    back.classList.toggle("on", k === LAB || SEQ[at - 1] === LAB);
    stages[k].classList.add("on", "seen"); show(k); pulse.classList.add("on");
    at = (at + 1) % SEQ.length;
  };
  var run = function () { clearInterval(timer); timer = 0; if (seen && !document.hidden) { step(); timer = setInterval(step, 1700); } };
  if (still) stages.forEach(function (x) { x.classList.add("seen"); });
  else {
    new IntersectionObserver(function (e) { seen = e[0].isIntersecting; run(); }, { threshold: 0.25 }).observe(map);
    document.addEventListener("visibilitychange", run);
    addEventListener("resize", function () { if (timer) show(last); });
  }
}

// ---- the config types itself: a line starts when those before it are typed, the line KonfAI writes back last ----
var yaml = document.querySelector(".yaml");
if (yaml && !still) {
  var lines = [...yaml.querySelectorAll("span")], typed = 0, label;
  lines.filter(function (l) { return !l.matches(".wb"); }).concat(lines.filter(function (l) { return l.matches(".wb"); })).forEach(function (line) {
    if (line.matches(".wb")) typed += 20; // a pause: KonfAI writes once the file is read
    [line, label = line.nextElementSibling].forEach(function (el) { el.style.setProperty("--n", line.textContent.length); el.style.setProperty("--at", typed); });
    typed += line.textContent.length;
  });
  // The lines' animations play once: removing the class and reading the layout lets them start over.
  var write = function () { yaml.classList.remove("run"); void yaml.offsetWidth; yaml.classList.add("run"); yaml.classList.remove("out"); };
  yaml.classList.add("out");
  yaml.addEventListener("animationend", function (e) {
    if (e.target === label && e.pseudoElement === "") setTimeout(function () { yaml.classList.add("out"); setTimeout(write, 400); }, 3500);
  });
  new IntersectionObserver(function (e, seen) { if (e[0].isIntersecting) { seen.disconnect(); write(); } }, { threshold: 0.5 }).observe(yaml);
}

// ---- the doors into the applications ----
(function () {
  // A Studio is the visitor's own, on their machine, at an address only they set (the Studio page's field).
  var HOME = "http://127.0.0.1:8730", none = document.getElementById("studio-none"), field = document.getElementById("studio-at");
  var studio = function () { try { return localStorage.getItem("konfai-studio") || HOME; } catch (e) { return HOME; } };
  if (field) {
    field.value = studio();
    field.addEventListener("change", function () {
      try { var u = new URL(field.value); if (/^https?:$/.test(u.protocol)) localStorage.setItem("konfai-studio", u.origin); } catch (e) {}
      field.value = studio();
    });
  }
  // A door asks whether the Studio answers before going there. If it does not, the page says so where it can,
  // or the door leads where its link does: the page that says how to get it.
  document.addEventListener("click", function (e) {
    var door = e.target.closest("[data-studio]");
    if (!door || e.button || e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault();
    var at = studio();
    fetch(at + "/", { mode: "no-cors", signal: AbortSignal.timeout(2500) }).then(
      function () { leave(at + "/" + door.getAttribute("data-studio")); },
      function () { if (!none) { leave(door.href); return; } none.querySelector("a").href = at + "/" + door.getAttribute("data-studio"); none.hidden = false; });
  });
})();

// ---- out of core: twelve real reads of a 1.98 GiB volume. Storage keeps it, memory holds one window, results go back ----
var ooc = document.getElementById("ooc");
if (ooc && ooc.getContext) (function () { // its own scope: its names are short, and the search above owns `box`
  var g = ooc.getContext("2d"), css = getComputedStyle(ooc), ready = 0;
  var HUE = css.getPropertyValue("--k-hue").trim(), INK = css.getPropertyValue("--k-hue-ink").trim(), MUTED = css.getPropertyValue("--muted").trim();
  // the plane is 1775 x 1331 pixels in chunks of 256; the windows are 512 wide and overlap, as the engine's patches do
  var PW = 1775, PH = 1331, P = 512, C = 256, XS = [0, 421, 842, 1263], YS = [0, 410, 819], N = 12, TILE = 320, TICK = 950, REST = 3;
  var box = function (x, y, w, h) { g.beginPath(); g.roundRect(x, y, w, h, 6); };
  var draw = function (t) {
    var dpr = devicePixelRatio || 1, W = ooc.clientWidth, H = ooc.clientHeight;
    if (ooc.width !== Math.round(W * dpr) || ooc.height !== Math.round(H * dpr)) { ooc.width = Math.round(W * dpr); ooc.height = Math.round(H * dpr); }
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    if (ready < 2) return;
    // three panels when there is room (storage, memory, the output), two on a phone
    var wide = W > 460, gap = wide ? 34 : 14, top = 20, u = Math.min(H - top, (W - gap * (wide ? 2 : 1)) / (wide ? 11 / 3 : 7 / 3)), ow = u * 4 / 3;
    var x0 = (W - (wide ? 2 * ow + u + 2 * gap : ow + u + gap)) / 2, mx = x0 + ow + gap, rx = mx + u + gap, y0 = top + (H - top - u) / 2;
    var k = Math.floor(t / TICK) % (N + REST), f = (t % TICK) / TICK, on = k < N, at = Math.min(k, N - 1), fade = k === N + REST - 1 ? 1 - f : 1;
    var win = function (i) { return [XS[i % 4] / PW * ow, YS[i >> 2] / PH * u, P / PW * ow, P / PH * u]; };
    var from = win(Math.max(0, at - 1)), to = win(at), m = on ? ease(f / 0.4) : 1, wx = from[0] + (to[0] - from[0]) * m, wy = from[1] + (to[1] - from[1]) * m, ww = to[2], wh = to[3];
    var grid = function (x) { // the chunks of the store
      g.globalAlpha = 0.14; g.strokeStyle = INK; g.lineWidth = 1; g.beginPath();
      for (var c = C; c < PW; c += C) { g.moveTo(x + c / PW * ow, y0); g.lineTo(x + c / PW * ow, y0 + u); }
      for (c = C; c < PH; c += C) { g.moveTo(x, y0 + c / PH * u); g.lineTo(x + ow, y0 + c / PH * u); }
      g.stroke();
    };
    g.font = css.font; g.textBaseline = "top"; g.globalAlpha = 1;
    g.fillStyle = MUTED; g.fillText("STORAGE \u00b7 1.98 GIB", x0, 1);
    g.fillStyle = INK; g.fillText("MEMORY \u00b7 0.50 MIB", mx, 1);
    // storage: the whole plane stays dim; the chunks under the window are read, and only the window is lit
    g.save(); box(x0, y0, ow, u); g.clip();
    g.globalAlpha = 0.34; g.drawImage(over, x0, y0, ow, u); grid(x0);
    if (on) {
      g.globalAlpha = 0.2; g.fillStyle = HUE;
      var cx0 = Math.floor(wx / ow * PW / C), cy0 = Math.floor(wy / u * PH / C), cx1 = Math.floor((wx + ww - 0.01) / ow * PW / C), cy1 = Math.floor((wy + wh - 0.01) / u * PH / C);
      g.fillRect(x0 + cx0 * C / PW * ow, y0 + cy0 * C / PH * u, (cx1 - cx0 + 1) * C / PW * ow, (cy1 - cy0 + 1) * C / PH * u);
      g.save(); g.beginPath(); g.rect(x0 + wx, y0 + wy, ww, wh); g.clip(); g.globalAlpha = 1; g.drawImage(over, x0, y0, ow, u); g.restore();
    }
    g.restore();
    // memory: that one window at full resolution, and nothing once the sweep is over
    var held = on ? 1 : k === N ? 1 - ease(f / 0.5) : 0, shown = on ? ease((f - 0.22) / 0.3) : 1;
    g.globalAlpha = 0.07; g.fillStyle = HUE; box(mx, y0, u, u); g.fill();
    g.save(); box(mx, y0, u, u); g.clip();
    var patch = function (i, alpha) { g.globalAlpha = alpha; g.drawImage(tiles, (i % 4) * TILE, (i >> 2) * TILE, TILE, TILE, mx, y0, u, u); };
    if (at && shown < 1) patch(at - 1, held);
    patch(at, held * (at ? shown : 1));
    g.restore();
    g.globalAlpha = 1; g.strokeStyle = INK; g.lineWidth = 1.5;
    if (on) {
      g.strokeRect(x0 + wx, y0 + wy, ww, wh); box(mx, y0, u, u); g.stroke();
      g.globalAlpha = 0.6; g.setLineDash([3, 5]); g.lineDashOffset = -t / 30;
      g.beginPath(); g.moveTo(x0 + wx + ww, y0 + wy + wh / 2); g.lineTo(mx - 5, y0 + u / 2); g.stroke();
    }
    if (wide) { // the output store: each window written in its place, the overlaps blended
      var done = on ? k : N, writing = on ? ease((f - 0.55) / 0.3) : 0;
      if (writing) { g.beginPath(); g.moveTo(mx + u + 5, y0 + u / 2); g.lineTo(rx + to[0], y0 + to[1] + wh / 2); g.stroke(); }
      g.setLineDash([]); g.globalAlpha = 1; g.fillStyle = MUTED; g.fillText("WRITTEN BACK \u00b7 " + (done + (writing > 0.5 ? 1 : 0)) + "/" + N, rx, 1);
      g.save(); box(rx, y0, ow, u); g.clip();
      g.globalAlpha = 0.05; g.fillStyle = HUE; g.fillRect(rx, y0, ow, u); grid(rx);
      for (var s = 0; s <= done && s < N; s++) {
        var w = win(s); g.globalAlpha = 0.3 * fade * (s === done ? writing : 1); g.fillStyle = HUE; g.fillRect(rx + w[0], y0 + w[1], w[2], w[3]);
      }
      g.restore();
      if (writing) { g.globalAlpha = writing; g.strokeRect(rx + to[0], y0 + to[1], ww, wh); }
    }
    g.setLineDash([]);
  };
  var over = new Image(), tiles = new Image(), raf = 0, frame = function (now) { draw(now); raf = requestAnimationFrame(frame); }, one = function () { draw(TICK * 6.8); };
  over.onload = tiles.onload = function () { ready++; if (still) one(); };
  over.src = "assets/ooc-overview.webp"; tiles.src = "assets/ooc-patches.webp";
  if (still) addEventListener("resize", one);
  else new IntersectionObserver(function (e) { cancelAnimationFrame(raf); if (e[0].isIntersecting) raf = requestAnimationFrame(frame); }).observe(ooc);
})();

// ---- IMPACT: its parts under tabs, one shown at a time; find in page and a link to a part open its tab ----
var parts = [...document.querySelectorAll(".pick [role=tab]")];
var part = function (tab) {
  parts.forEach(function (other) {
    var panel = document.getElementById(other.id.slice(2));
    other.setAttribute("aria-selected", other === tab); other.tabIndex = other === tab ? 0 : -1;
    if (other === tab) panel.removeAttribute("hidden"); else panel.setAttribute("hidden", "until-found");
  });
  tab.scrollIntoView({ block: "nearest", inline: "nearest" });
};
parts.forEach(function (tab, i) {
  tab.addEventListener("click", function () { part(tab); });
  tab.addEventListener("keydown", function (e) {
    var to = { ArrowRight: i + 1, ArrowLeft: i - 1 + parts.length, Home: 0, End: parts.length - 1 }[e.key];
    if (to === undefined || e.altKey || e.ctrlKey || e.metaKey) return; // Alt and an arrow is the browser's Back
    e.preventDefault(); to = parts[to % parts.length]; part(to); to.focus();
  });
  var panel = document.getElementById(tab.id.slice(2));
  panel.addEventListener("beforematch", function () { part(tab); });
  if (location.hash === "#" + panel.id) { part(tab); panel.scrollIntoView(); } // Firefox opens the part a link names before this script runs
});

// ---- IMPACT: a slider laid over its picture sets the layer read, or where the MR sits; each is shown at work once, then left to the visitor ----
function ease(f) { f = Math.max(0, Math.min(1, f)); return f * f * (3 - 2 * f); }
function play(range, path, ms) { // walks a slider along a path while it is in view; the first touch ends the walk
  var k = 0, timer = 0, end = function () { clearInterval(timer); k = path.length; };
  if (still) return;
  range.addEventListener("pointerdown", end); range.addEventListener("keydown", end);
  new IntersectionObserver(function (seen) {
    clearInterval(timer);
    if (seen[0].isIntersecting && k < path.length) timer = setInterval(function () {
      range.value = path[k++]; range.dispatchEvent(new Event("input"));
      if (k >= path.length) clearInterval(timer);
    }, ms);
  }, { threshold: 0.6 }).observe(range);
}
document.querySelectorAll(".walk input").forEach(function (range) {
  var card = range.closest("article"), says = card.querySelector(".says");
  var set = function () {
    card.style.setProperty("--i", range.value);
    says.textContent = range.dataset.says.split("|")[range.value];
    range.setAttribute("aria-valuetext", says.textContent);
  };
  range.addEventListener("input", set); set();
  play(range, [0, 1, 2, 3, 4, 5, 6, 7], 1100);
});
document.querySelectorAll(".valley input").forEach(function (range) {
  var card = range.closest("article"), lines = card.querySelectorAll("polyline"), dots = card.querySelectorAll(".valley i"), keys = card.querySelectorAll(".keys b"), off = card.querySelector("[role=img] span");
  var sweep = [], v = +range.value, d = 2;
  var set = function () {
    var mm = +range.value, read = [];
    card.style.setProperty("--mm", mm);
    off.textContent = (mm > 0 ? "+" : mm < 0 ? "−" : "") + Math.abs(mm) + " mm";
    lines.forEach(function (line, n) { // a curve is drawn in percent of the plot: twice its value in place at the top, 0.85 of it at the bottom
      var y = line.points.getItem((mm + 20) / 2).y;
      dots[n].style.setProperty("--y", y);
      keys[n].textContent = "×" + (2 - y * 0.0115).toFixed(2);
      read.push(keys[n].parentNode.textContent);
    });
    range.setAttribute("aria-valuetext", off.textContent + ": " + read.join(", "));
  };
  range.addEventListener("input", set); set();
  do { v += d; if (Math.abs(v) === 16) d = -d; sweep.push(v); } while (v !== +range.value || d < 0); // out to 16 mm, across to -16, and back
  play(range, sweep, 240);
});

// ---- IMPACT, the scan: a chip names it. A scan is its sheets, which the stylesheet holds, and the numbers measured on it, which its chip holds ----
var cases = document.querySelector(".case"), place = document.querySelector("main");
if (cases) (function () {
  var walk = document.querySelector(".walk input"), valley = document.querySelector(".valley"), curves = valley.querySelectorAll("polyline");
  var first = cases.querySelector("button"); // the scan the page is written with: its numbers are read off the page
  first.dataset.says = walk.dataset.says; first.dataset.curves = Array.from(curves, function (c) { return c.getAttribute("points"); }).join(";");
  cases.addEventListener("click", function (e) {
    var chip = e.target.closest("button");
    if (!chip || chip.getAttribute("aria-pressed") === "true") return;
    cases.querySelectorAll("button").forEach(function (other) { other.setAttribute("aria-pressed", other === chip); });
    place.dataset.case = chip.dataset.case;
    walk.dataset.says = chip.dataset.says;
    chip.dataset.curves.split(";").forEach(function (points, n) { curves[n].setAttribute("points", points); });
    valley.querySelector("polygon").setAttribute("points", curves[0].getAttribute("points") + " 100,100 0,100");
    walk.dispatchEvent(new Event("input")); valley.querySelector("input").dispatchEvent(new Event("input"));
    place.dispatchEvent(new Event("scan"));
  });
})();

// ---- IMPACT, the sampled route: a descent along one axis that reads 64 places drawn anew at each iteration, run here on the measured distances ----
var routes = document.querySelector(".routes .sampled");
if (routes) (function () {
  var N = 64, R = 64, W = R * 21, LAST = 60, sheet = new Image(), px, cells, mm, k, trace, even, timer = 0, watch, top, fall, gain;
  var g = routes.querySelector("canvas").getContext("2d"), pair = new Image(), css = getComputedStyle(routes), lines = routes.querySelectorAll("polyline"), under = routes.querySelector("polygon"), says = routes.querySelectorAll("b");
  var distance = function (at) { // what a place reads with the MR `at` millimetres off, between the two maps measured around it
    var u = (Math.min(20, Math.max(-20, at)) + 20) / 2, i = Math.min(19, Math.floor(u)), t = u - i;
    return function (c) { return ((1 - t) * px[c + 4 * R * i] + t * px[c + 4 * R * (i + 1)] - 1) / 127; }; // a grey of the sheet is 1 + 127 times a distance
  };
  var loss = function (at, drawn) { return drawn.map(distance(at)).reduce(function (a, b) { return a + b; }) / N; }; // the mean over the places drawn
  var again = function () { mm = 20; k = 0; trace = [[], []]; };
  var square = function (c) { var x = c / 4 % W, y = Math.floor(c / 4 / W); return [x * 5, y * 5, (x - x % 3) * 10 + 3.5, (y - y % 3) * 10 + 3.5]; }; // a place on the pair's sheet, and its square in the canvas, on a grid
  var plotted = function (v) { return k + "," + ((top - v) / fall * 100).toFixed(1); }; // the plot runs from the loss `top` down by `fall`
  var step = function () {
    var drawn = [], here, slope, read = distance(mm), off = Math.round(mm / css.getPropertyValue("--span") * 320); // how far the MR is, in pixels of the sheet
    while (drawn.length < N) drawn.push(cells[Math.floor(Math.random() * cells.length)]);
    here = loss(mm, drawn); slope = (loss(mm + 2, drawn) - loss(mm - 2, drawn)) / 4;
    g.clearRect(0, 0, 640, 640); g.shadowColor = css.getPropertyValue("--k-hue"); g.shadowBlur = 26;
    drawn.forEach(function (c) { var p = square(c), v = read(c); g.globalAlpha = Math.min(1, 0.3 + 1.8 * v * v); g.fillRect(p[2], p[3], 23, 23); g.fillRect(p[2], p[3], 23, 23); }); // a halo as bright as the distance read there
    g.globalAlpha = 1; g.shadowBlur = 0; g.lineWidth = 2; g.strokeStyle = css.getPropertyValue("--k-hue-ink");
    drawn.forEach(function (c) { // a place is nine pixels of the pair, enlarged: the CT, and over it the MR where it now sits
      var p = square(c), i, sx, sy, mr;
      for (i = 0; i < 9; i++) {
        sx = p[0] + 2 * (i % 3); sy = p[1] + 2 * Math.floor(i / 3); mr = 320 + sx - off;
        g.drawImage(pair, sx, sy, 1, 1, p[2] + 8 * (i % 3), p[3] + 8 * Math.floor(i / 3), 7, 7);
        g.globalCompositeOperation = "screen"; if (mr >= 320 && mr < 640) g.drawImage(pair, mr, sy, 1, 1, p[2] + 8 * (i % 3), p[3] + 8 * Math.floor(i / 3), 7, 7);
        g.globalCompositeOperation = "source-over";
      }
      g.strokeRect(p[2] - 2, p[3] - 2, 27, 27);
    });
    even = k ? even + (here - even) / 4 : here;
    trace[0].push(plotted(here)); trace[1].push(plotted(even));
    lines.forEach(function (line, n) { line.setAttribute("points", trace[n].join(" ")); });
    under.setAttribute("points", trace[1].join(" ") + " " + k + ",100 0,100");
    says[0].textContent = k; says[1].textContent = here.toFixed(3);
    routes.style.setProperty("--mm", mm.toFixed(2));
    mm -= Math.max(-1.5, Math.min(1.5, gain * slope)); k++;
  };
  sheet.onload = function () {
    var canvas = document.createElement("canvas"), g = canvas.getContext("2d"), c;
    canvas.width = W; canvas.height = R; g.drawImage(sheet, 0, 0);
    px = g.getImageData(0, 0, W, R).data; cells = [];
    for (c = 0; c < 4 * W * R; c += 4) if (c / 4 % W < R && px[c]) cells.push(c); // the body, read off the first map: black lies outside
    var whole = function (i) { // the loss of map i over the whole body, and what drawing N places adds to it
      var sum = 0, squares = 0;
      cells.forEach(function (c) { var v = (px[c + 4 * R * i] - 1) / 127; sum += v; squares += v * v; });
      sum /= cells.length; return [sum, Math.sqrt((squares / cells.length - sum * sum) / N)];
    };
    var start = whole(20), low = start[0];
    for (c = 0; c < 20; c++) low = Math.min(low, whole(c)[0]);
    top = start[0] + 2 * start[1]; fall = top - low + 2 * start[1]; // the plot holds the descent and its noise
    gain = 13 / (start[0] - low); // a step in proportion to the scan's own fall: the same descent on a shallow valley
    again();
    if (still) { while (k <= LAST) step(); return; }
    watch = watch || new IntersectionObserver(function (seen) {
      clearInterval(timer);
      if (seen[0].isIntersecting) timer = setInterval(function () { // 60 iterations, a pause on the result, and again
        if (k > LAST + 14) again();
        if (k <= LAST) step(); else k++;
      }, 150);
    });
    watch.observe(routes);
  };
  var read = function () { // the scan's own sheets: the pair first, since a place is drawn from it
    var scan = "assets/impact/" + (place.dataset.case === "pelvis" ? "pelvis/" : "");
    pair.onload = function () { sheet.src = scan + "sampled.webp"; }; pair.src = scan + "fuse.webp";
  };
  place.addEventListener("scan", read); read();
})();

// ---- an app to run: the commands of a task, for a terminal and for Python ----
var word = function (s) { return /^[\w.\/-]+$/.test(s) ? s : "'" + s.replace(/'/g, "'\\''") + "'"; }; // a file's name, as a shell takes it
var copies = function (app) { return (app.said.models || []).length < 2 && app.said.tta || 0; }; // a single network's spread is that of its test-time copies
var flat = function (app) { return String(app.said.dimensions) === "2"; }; // it reads photographs alone: a registration of two is run as any other app, impact-reg-konfai registers volumes
var takes = function (app) { // the files an app needs, one named scan, several by what they are
  var needed = Object.entries(app.said.inputs || {}).filter(function (slot) { return slot[1].required !== false; });
  return needed.length < 2 ? [flat(app) ? "image.png" : "scan.nii.gz"] : needed.map(function (slot) { return slot[0].toLowerCase() + (slot[1].volume_type === "FIDUCIALS" ? ".fcsv" : flat(app) ? ".png" : ".nii.gz"); });
};
var script = function (head, body) { return head + '\nif __name__ == "__main__":  # its workers import this file\n' + "    " + body.replace(/\n(?=.)/g, "\n    "); };
var embedded = function (ref, chain) { return '<script type="module" src="' + EDGE + '"><\/script>\n<konfai-app ref="' + ref + '"' + (chain ? ' chain="' + chain + '"' : "") + '></konfai-app>'; }; // the two lines another page takes
var WHERE = "  # its last line says where the result is";
var COMMANDS = {
  pair: function (app) { // a registration: impact-reg-konfai reads IMPACT-Reg's repository unless told another. Its uncertainty is how two presets disagree
    var first = app.preset || "", sets = function (p) { return String(((app.said.presets || {})[p] || {}).set || ""); }, pairs = [first].concat(app.presets.filter(function (p) { return sets(p) !== sets(first); })).slice(0, 2).map(function (p) { return app.name + (p ? "#" + p : ""); }), named = pairs[0];
    var wrote = "output/P000/" + (app.said.outputs && app.said.outputs.DisplacementField ? "DisplacementField.mha" : "Transform.h5");
    var home = app.ref.split(":")[0], away = home !== "VBoussot/ImpactReg", run = (away ? "KONFAI_IMPACTREG_REPO=" + word(home) + " " : "") + "impact-reg-konfai ", both = " -f fixed.nii.gz -m moving.nii.gz";
    var python = function (lines) { return script("from pathlib import Path\n" + (away ? 'import os\n\nos.environ["KONFAI_IMPACTREG_REPO"] = ' + JSON.stringify(home) + "  # before the import\n" : "") + "from impact_reg_konfai.impact_reg import ImpactRegKonfAIApp\n", "app = ImpactRegKonfAIApp()\n" + lines); };
    var pair = '    [Path("fixed.nii.gz")], [Path("moving.nii.gz")],\n';
    return { pip: "impact-reg-konfai",
      inference: [run + "register " + named + both + " -o output/ --gpu 0", python('app.register(\n    ["' + named + '"],\n' + pair + '    output=Path("output"), gpu=[0],\n)')],
      evaluation: [run + "eval --transform " + wrote + both + " -o evaluation/ --gpu 0", python("app.evaluate(\n" + pair + '    [Path("' + wrote + '")],\n    output=Path("evaluation"), gpu=[0],\n)')],
      uncertainty: [run + "register " + pairs.join(" ") + both + " --uncertainty -o output/ --gpu 0\n" + run + "uncertainty -i output/P000/InferenceStack.mha -o uncertainty/ --gpu 0", python('app.register(\n    ["' + pairs.join('", "') + '"],\n' + pair + '    output=Path("output"), uncertainty=True, gpu=[0],\n)\napp.uncertainty(\n    [Path("output/P000/InferenceStack.mha")],\n    output=Path("uncertainty"), gpu=[0],\n)')] };
  },
  app: function (app) {
    var ref = app.ref + (app.preset ? "#" + app.preset : ""), files = takes(app), given = files.map(function (f) { return " -i " + word(f); }).join(""), paths = "    [" + files.map(function (f) { return "[Path(" + JSON.stringify(f) + ")]"; }).join(", ") + "]", tta = copies(app);
    var python = function (lines) { return script("from pathlib import Path\nfrom konfai_apps import KonfAIApp\n", 'app = KonfAIApp("' + ref + '", download=False, force_update=False)\n' + lines); }, at = app.ref.split(":");
    return { pip: "konfai-apps",
      inference: ["konfai-apps infer " + ref + given + " -o output/" + WHERE, python("app.infer(\n" + paths + ',\n    output=Path("output"),\n)')],
      evaluation: ["konfai-apps eval " + app.ref + " -i result.mha --gt reference.mha -o evaluation/  # the scores: Metric_TRAIN.json", python('app.evaluate(\n    [[Path("result.mha")]], gt=[[Path("reference.mha")]],\n    output=Path("evaluation"),\n)')],
      uncertainty: ["konfai-apps pipeline " + ref + given + (tta ? " --tta " + tta : "") + " -uncertainty -o output/", python("app.pipeline(\n" + paths + ', gt=None,\n    output=Path("output"), ' + (tta ? "tta=" + tta + ", " : "") + "uncertainty=True,\n)")],
      training: ["konfai-apps fine-tune " + app.ref + " my-app -d Dataset/ --epochs 10 -o my-app/ --gpu 0", python('app.fine_tune(\n    Path("Dataset"), name="my-app",\n    output=Path("my-app"), epochs=10, gpu=[0],\n)')],
      scratch: ["hf download " + at[0] + ' --include "' + at[1] + '/*" --local-dir .\ncd ' + at[1] + "  # your cases go in its Dataset/ folder\nkonfai TRAIN --config Config.yml --gpu 0"] };
  }
};

var lit = function (viz) { viz.querySelector("input").addEventListener("input", function (e) { viz.classList.add("held"); viz.style.setProperty("--x", e.target.value + "%"); }); return viz; }; // the plane of light passes by itself until someone moves it
document.querySelectorAll(".scan").forEach(lit);
document.querySelectorAll(".scan + .chips").forEach(function (chips) {
  var result = chips.previousElementSibling.querySelector("img"), named = chips.previousElementSibling.querySelector("b");
  chips.addEventListener("click", function (e) { // a chip names what the plane uncovers
    var chip = e.target.closest("button");
    if (!chip) return;
    chips.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", b === chip); });
    result.src = chip.dataset.src; result.alt = named.textContent = chip.textContent;
  });
});

// ---- the screens: the strip and a click on a neighbour bring a screen to the middle; a click on that one opens it ----
var reel = document.getElementById("reel");
if (reel) (function () { // its own scope, like the canvas above
  var slides = [...reel.children], picks = document.querySelectorAll("#strip button"), zoom = document.getElementById("zoom"), large = zoom.insertBefore(new Image(), zoom.firstChild), at = 0;
  var go = function (i) { reel.scrollTo({ left: slides[i].offsetLeft - (reel.clientWidth - slides[i].offsetWidth) / 2, behavior: still ? "auto" : "smooth" }); };
  var watch = new IntersectionObserver(function (seen) {
    seen.forEach(function (one) { if (one.isIntersecting) at = slides.indexOf(one.target); });
    picks.forEach(function (pick, i) { pick.setAttribute("aria-current", i === at); slides[i].classList.toggle("on", i === at); });
  }, { root: reel, threshold: 0.6 });
  slides.forEach(function (slide, i) {
    watch.observe(slide);
    picks[i].addEventListener("click", function () { go(i); });
    slide.querySelector("button").addEventListener("click", function () {
      if (i !== at) return go(i);
      var shown = slide.querySelector("img");
      large.src = shown.currentSrc; large.alt = shown.alt; zoom.showModal();
    });
  });
  reel.scrollLeft = slides[1].offsetLeft - (reel.clientWidth - slides[1].offsetWidth) / 2; // it opens with a neighbour on each side
  zoom.addEventListener("click", function () { zoom.close(); }); // anywhere: the picture, its ground, the cross
})();

// ---- copy: a button on every code block of the inner pages ----
var status = document.createElement("span"); // what a screen reader hears after a copy
status.className = "vh"; status.setAttribute("role", "status"); document.body.appendChild(status);
var said = 0, announce = function (text) { // emptied first, so the same words are heard again
  clearTimeout(said); status.textContent = "";
  said = setTimeout(function () { status.textContent = text; said = setTimeout(function () { status.textContent = ""; }, 1500); }, 50);
};
var copy = function (button, text) {
  var label = button.label = button.label || button.textContent, done = function () {
    button.classList.add("done"); button.textContent = "Copied"; announce("Copied to the clipboard");
    clearTimeout(button.reset);
    button.reset = setTimeout(function () { button.textContent = label; button.classList.remove("done"); }, 1500);
  };
  if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, function () {});
};
var copyable = function (pre) {
  var b = document.createElement("button"); b.type = "button"; b.className = "copy-btn"; b.textContent = "Copy";
  b.addEventListener("click", function () { copy(b, pre.querySelector("code") ? pre.querySelector("code").innerText : pre.innerText.replace(/Cop(y|ied)$/, "")); });
  pre.appendChild(b);
};
document.querySelectorAll(".inner pre").forEach(copyable);

// ---- the published apps. Nothing about an app is written on this site: a tile is drawn from its repository on Hugging Face, by the rules of "How it appears" in the docs (usage/packaging-apps) ----
var HUB = "https://huggingface.co/", quiet = { referrerPolicy: "no-referrer" }, OURS = /^(VBoussot|HCedric|fideus-labs)\//; // whose code this project vouches for: the other authors stand apart
// An app of ours runs in the browser when its folder holds the manifest konfai-apps bundle --onnx writes beside the
// graph, or when its app.json says "edge": a registration KonfAI Edge computes with no graph.
var answer = function (r) { if (!r.ok) throw r.status; return r.json(); };
var el = function (name, cls, text) { var e = document.createElement(name); if (cls) e.className = cls; if (text) e.textContent = text; return e; }; // what an author wrote only ever enters as text, or by `rich`
var parsed = function (html) { return new DOMParser().parseFromString(typeof html === "string" ? html : "", "text/html").body; };
var rich = function (from, to) { // an author's HTML, built again: its words, their bold, italics, code and lines, its https links. No other tag nor attribute enters
  from.childNodes.forEach(function (n) {
    if (n.nodeType === 3) return to.append(n.data);
    if (n.nodeType !== 1 || /^(SCRIPT|STYLE)$/i.test(n.tagName)) return;
    var link = n.tagName === "A" && /^https:/i.test(n.getAttribute("href")), kept = link || /^(B|STRONG|I|EM|CITE|CODE|BR|P|UL|OL|LI)$/.test(n.tagName) ? to.appendChild(el(n.tagName)) : to;
    if (link) { kept.href = n.getAttribute("href"); kept.target = "_blank"; kept.rel = "noopener"; }
    rich(n, kept);
  });
  return to;
};
var sentence = function (html) { // the first one of a description, which may hold HTML
  var said = parsed(typeof html === "string" ? html.replace(/<br\s*\/?>/g, " ") : "").textContent.replace(/\s+/g, " ").trim();
  return (said.match(/^.{12,130}?\.(?= |$)/) || [said.length > 130 ? said.slice(0, 129) + "…" : said])[0];
};
var SCANS = { CT: /\bCT\b/i, CBCT: /\bCBCT\b/i, MR: /\bMRI?\b/i, PET: /\bPET\b/i, ultrasound: /ultrasound/i, "X-ray": /\bx-?ray|radiograph/i, microscopy: /microscop|histolog|fluorescen|H&E/i, photograph: /photograph|fundus|dermoscop|\w+oscopy frame/i }; // as an input's name says them
var scans = function (said) { return Object.keys(SCANS).filter(function (s) { return SCANS[s].test(said); }); };
var picture = function (src, alt) { var img = new Image(); img.alt = alt || ""; img.referrerPolicy = "no-referrer"; img.loading = "lazy"; img.src = src; return img; };
var draw = function (app) { // the result under the plane of light. Past the plane, the app's scan, or the result in grey; a picture of a whole body, more than twice as wide as high, passes under the plane itself. Without a picture, the app's name in the colours of its structures
  var viz = el("div", "viz scan" + (app.input ? " both" : "")), body = el("i"), range = el("input"), tones = Object.values(app.said.terminology || {}).map(function (t) { return t.color; }).filter(function (c) { return /^#[0-9a-f]{6}$/i.test(c); }).slice(0, 12);
  range.type = "range"; range.value = 56; range.setAttribute("aria-label", "Move the plane of light");
  if (app.preview) {
    body.append(picture(app.preview, "A result of " + app.title), picture(app.input || app.preview));
    body.firstChild.onload = function () { var ratio = this.naturalWidth / this.naturalHeight; viz.classList.toggle("couch", ratio > 2); viz.style.setProperty("--r", ratio); };
  } else { body.className = "word"; body.style.setProperty("--n", Math.max(6, app.pick.length)); if (tones.length > 1) body.style.setProperty("--tones", tones.join(",")); body.append(el("span", "", app.pick), el("span", "", app.pick)); body.lastChild.ariaHidden = true; }
  body.append(range); viz.append(body); if (app.input) viz.append(el("b", "", app.names[0]), el("b", "", app.names[1]));
  return lit(viz);
};
var stem = function (word) { return word.replace(/^synth.*/, "synth").replace(/(.{4})(ies|ei|eus|ae)$/, "$1").replace(/(...)s$/, "$1"); }; // lungs finds lung, nuclei finds nucleus, synthetic finds synthesis
var plain = function (text) { return text.toLowerCase().replace(/[^a-z0-9.]+/g, " ").replace(/\bmri\b/g, "mr").replace(/\btooth\b/g, "teeth").replace(/\bfoot\b/g, "feet").replace(/\bcardi(ac|ology)\b/g, "heart").replace(/\boars?\b/g, "organs at risk").trim(); };
var address = function (app, task) { return "apps.html?app=" + encodeURIComponent(app.ref).replace(/%2F/g, "/").replace(/%3A/g, ":") + (app.preset ? "&preset=" + encodeURIComponent(app.preset) : "") + "#" + task; };
var FAVORITES = "konfai-favorites", favorites = function () { try { return JSON.parse(localStorage.getItem(FAVORITES)) || []; } catch (error) { return []; } }; // the apps the reader starred, by name, in this browser alone
var starred = function (card) { var kept = favorites(); return card.some(function (app) { return kept.includes(app.ref); }); };
var star = function (card) { // a button that keeps a method among the favorites, or lets it go
  var b = el("button", "star"), say = function () { var its = card(), on = starred(its); b.setAttribute("aria-label", "Favorite" + (its[0] ? ": " + its[0].title : "")); b.setAttribute("aria-pressed", on); b.textContent = on ? "★" : "☆"; b.title = on ? "Remove from favorites" : "Add to favorites"; };
  b.type = "button";
  b.addEventListener("click", function () {
    var its = card().map(function (app) { return app.ref; }), kept = favorites().filter(function (ref) { return !its.includes(ref); });
    try { localStorage.setItem(FAVORITES, JSON.stringify(starred(card()) ? kept : kept.concat(its[0]))); } catch (error) {} // a browser that keeps nothing
    document.dispatchEvent(new Event("favorites"));
  });
  document.addEventListener("favorites", say); b.say = say; if (card().length) say();
  return b;
};
var called = function (app) { return app.title + (plain(app.pick) === plain(app.title) ? "" : " · " + app.pick); }; // its method, then the model
var about = function (app) { return app.line + (app.reads.length ? " Reads " + app.reads.join(", ").replace(/, (\w+)$/, " or $1") + "." : ""); };
var gathers = function (model) { return (model.cardData || {}).license_name === "per-app"; }; // a repository of many authors' methods, whose card leaves the license to each app: there an app is named by its app.json. Elsewhere a repository is one method, and its apps are that method's models
var asks = function (said) { return said.protocols.map(function (one) { return one !== "click" ? one : said.corrections === false ? "positive" : "positive negative"; }).join(" "); }; // the marks a prompted app reads
var structures = function (app) { return Object.keys(app.said.terminology || {}).length; };
var weight = function (app) { // what the page downloads to run it: its graph and its models, in bytes
  return app.weight = app.weight || fetch(HUB + "api/models/" + app.ref.replace(":", "/tree/main/"), quiet).then(answer).then(function (files) {
    return files.reduce(function (sum, f) { return sum + (/\/model\.onnx(\.data)?$|\.safetensors$/.test(f.path) ? f.size : 0); }, 0);
  }).catch(function () { app.weight = null; return 0; });
};
var spoken = function (part) { return part.replace("LicenseRef-", "").replace(/-(?=[a-z])/g, " "); }; // a license's identifier, as words
var licenses = function () { return licenses.asked = licenses.asked || fetch(HUB + "datasets/fideus-labs/fidopt/resolve/main/licenses.json", quiet).then(answer).then(function (list) { return list.licenses; }); }; // every license an app names, with the use it leaves
var appsOf = function (model) { // the apps of a repository, each from its app.json, asked once
  var card = model.cardData || {}, title = String(card.title || model.id.split("/")[1]);
  return model.said = model.said || Promise.all(model.apps.map(function (name) {
    var at = HUB + model.id + "/resolve/main/" + name + "/", own = function (stem) { var f = [stem + ".webp", stem + ".png"].filter(function (f) { return model.files.includes(name + "/" + f); })[0]; return f && at + f; };
    return fetch(at + "app.json", quiet).then(answer).then(function (said) {
      if (!said.display_name || said.legacy === true) throw 0; // konfai-apps would not load the first, nor list the second
      var first = function (slots) { return String((Object.values(slots || {})[0] || {}).display_name || ""); }, pair = said.task === "registration", slots = Object.values(said.inputs || {}).map(function (slot) { return slot.display_name; }).join(" "), reads = scans(slots); if (!reads.length) reads = scans((model.tags || []).join(" "));
      var presets = pair ? Object.keys(said.presets || {}).filter(function (p) { return /^[\w.-]+$/.test(p); }) : [], gathered = gathers(model), method = gathered ? said.display_name.replace(/^\w+: | \(.*|, .*/g, "") : title, pick = name.replace(RegExp("^" + method.replace(/[^a-z0-9]+/gi, "[^a-z0-9]+") + "[^a-z0-9]+", "i"), "") || name;
      var app = { ref: model.id + ":" + name, gathered: gathered, name: name, title: method, pick: pick.replace(/[_-]/g, " "), blurb: !gathered && String(card.short_description || "").slice(0, 130), said: said, licensed: model.files.includes(name + "/LICENSE"), license: ((model.tags || []).find(function (t) { return t.startsWith("license:"); }) || "").slice(8), trains: model.files.includes(name + "/Config.yml"), tunes: model.files.includes(name + "/model.train.onnx"), browser: OURS.test(model.id) && (!!said.edge || model.files.includes(name + "/manifest.json")), task: /^(segmentation|synthesis|registration)$/.test(said.task) ? said.task : "app", line: sentence(said.short_description), reads: pair ? [] : reads,
        presets: presets,
        preview: own("preview"), input: own("preview_input"), offers: ["evaluation"].concat(pair && presets.length < 2 ? [] : "uncertainty").filter(function (part) { return pair && part === "evaluation" && String(said.dimensions) !== "2" || model.files.some(function (f) { return f.toLowerCase().startsWith((name + "/" + part).toLowerCase()) && /\.yml$/.test(f); }); }), names: pair ? ["After", "Before"] : [first(said.outputs), first(said.inputs)] };
      app.about = " " + plain([app.ref, app.title, app.task, pair ? "align two scans" : "", said.protocols ? "click box prompt interactive" : "", /nucle|\bcell|H&E|fluoresc/i.test(app.line) ? "microscopy histology cells" : "", app.task === "segmentation" && /\b(CT|MR)\b/.test(reads) ? "radiotherapy contouring organs at risk" : "", app.line, app.blurb, slots, reads.join(" ")].join(" "));
      app.words = app.about + " " + plain([].concat(Object.keys(said.presets || {}), Object.values(said.terminology || {}).map(function (t) { return t.name; })).join(" ").replace(/vertebra/, "spine $&"));
      return app;
    }).catch(function () {}); // an app.json that does not load leaves its app out
  })).then(function (apps) { return apps.filter(Boolean).sort(function (a, b) { return !!b.preview - !!a.preview || structures(b) - structures(a) || (a.name < b.name ? -1 : 1); }); }); // the app with a picture that finds the most structures speaks for its repository
};
var HUES = { segmentation: "hue-apps", synthesis: "hue-scout", registration: "hue-edge", app: "hue-mcp" };
// KonfAI Edge's package, NiiVue included, from npm by jsDelivr: one address per version, the one every site loads. And the training's example, a folder of a dataset on Hugging Face
var EDGE = "https://cdn.jsdelivr.net/npm/@fideus-labs/konfai-edge@0.1.1/js/konfai-elements.js", EXAMPLE = "datasets/VBoussot/konfai-demo", FOLDER = "Training/", HELD_OUT = "Dataset/1PC095/";
var shelf = document.querySelector(".shelf"), listed;
var ours = function (model) { return OURS.test(model.id); }, theirs = function (model) { return !ours(model); };
var hub = function () { return listed = listed || fetch(HUB + "api/models?filter=konfai&sort=downloads&direction=-1&expand[]=siblings&expand[]=tags&expand[]=cardData&limit=1000", quiet).then(answer).then(function (models) { // `filter`: the API ignores `library`
  return models.filter(function (model) {
    model.files = model.siblings.map(function (f) { return f.rfilename; });
    model.apps = model.files.filter(function (f) { return /^[\w.-]+\/app\.json$/.test(f); }).map(function (f) { return f.split("/")[0]; }); // an app is a folder that holds an app.json
    return model.apps.length;
  });
}).then(function (models) { return models.sort(function (a, b) { return gathers(a) - gathers(b); }); }); };
var cards = function (whose) { // the methods, each with its apps: one method may have some in several repositories of ours
  return hub().then(function (models) { return Promise.all(models.filter(whose).map(appsOf)); }).then(function (lists) {
    var found = new Map(), apps = lists.flat(), here = Object.fromEntries(apps.map(function (app) { return [app.ref, app.browser]; }));
    apps.forEach(function (app) {
      if (Object.values(app.said.needs || {}).some(function (ref) { return here[(/:/.test(ref) ? "" : app.ref.split(":")[0] + ":") + String(ref).split("#")[0]] === false; })) app.browser = false; // an app it runs has no graph for the page
      var key = (OURS.test(app.ref) ? "" : app.ref.split(":")[0]) + " " + app.title, card = found.get(key) || [], twin = card.findIndex(function (other) { return plain(other.pick) === plain(app.pick) && other.ref.split(":")[0] !== app.ref.split(":")[0]; });
      if (twin < 0) found.set(key, card.concat(app)); else if (app.browser && !card[twin].browser) card[twin] = app; // of two copies, the one this page runs
    });
    var rank = function (card) { return !card[0].gathered ? 0 : card[0].browser ? 1 : 2; }; // among the gathered ones, those this page runs come first
    return [...found.values()].sort(function (a, b) { return rank(a) - rank(b); });
  });
};

// ---- the gallery: a card per method, a dozen at first; a search or a task leaves those that match ----
if (shelf) (function () {
  var racks = shelf.querySelectorAll(".apps"), have = shelf.querySelector(".have"), find = document.getElementById("find"), more = shelf.querySelector(".more"), said = shelf.querySelector("[role=status]"), tiles = [], task = "", words = [], whole = false;
  var fits = function (app) { return (!task || (task === "favorites" ? app.starred : task === "clicks" ? app.said.protocols : task === "microscopy" ? app.about.includes(" microscopy") : app.task === task)) && words.every(function (w) { return app.words.includes(w.length < 5 ? " " + w : w); }); }; // a short word starts one: "CT" is not in "structures"
  var tells = function (tile) { // its name first, then what it is about
    var typed = plain(find.value).trim();
    return typed && tile.card.some(function (app) { return plain(app.title).startsWith(typed) || plain(app.name.replace(/[_-]/g, " ")).startsWith(typed); }) ? 2
      : +tile.card.some(function (app) { return words.every(function (w) { return app.about.includes(w.length < 5 ? " " + w : w); }); });
  };
  var tile = function (card) {
    var box = el("article", "app k-card " + HUES[card[0].task]), name = el("a", "", card[0].title), h = el("h3");
    h.append(name); box.append(draw(card[0]), h, el("p", "", card[0].blurb || card[0].line), star(function () { return card; })); box.card = card;
    return box;
  };
  var liked = have.querySelector("[data-task=favorites]");
  var sort = function () {
    tiles.forEach(function (tile) { var on = starred(tile.card); tile.card.forEach(function (app) { app.starred = on; }); });
    liked.hidden = task !== "favorites" && !tiles.some(function (tile) { return tile.card[0].starred; });
    var few = !whole && !task && !words.length, left = tiles.filter(function (tile) {
      var fit = tile.card.filter(fits), named = words.filter(function (w) { return !plain(tile.card[0].title).includes(w); }), first = named.length && fit.filter(function (app) { return named.every(function (w) { return plain(app.pick).includes(w); }); })[0] || fit[0]; // the model the search names, or the first that answers it
      tile.classList.toggle("off", !first); if (first) tile.querySelector("a").href = address(first, "inference");
      return first;
    }).length;
    shelf.classList.toggle("few", few); more.hidden = !few; more.querySelector("b").textContent = left + " methods";
    racks[1].parentNode.hidden = !racks[1].querySelector(".app:not(.off)");
    said.textContent = !tiles.length || !task && !words.length ? "" : left ? left + (left > 1 ? " apps" : " app") : "No app matches" + (task ? " in this group: try All." : ". Try an organ, a scan or a method.");
  };
  var order = function () { // the app named, those about it, then those that also find it
    racks.forEach(function (rack) { rack.append(...tiles.filter(function (tile) { return tile.parentNode === rack; }).sort(function (a, b) { return tells(b) - tells(a); })); });
  };
  var fill = function (rack, whose) { return cards(whose).then(function (found) { // the favorites first
    found = found.sort(function (a, b) { return starred(b) - starred(a); }).map(tile); rack.replaceChildren(...found); tiles = tiles.concat(found); sort(); order(); }); };
  shelf.addEventListener("pointermove", function (e) { // on a card, the plane of light follows the pointer
    var viz = e.pointerType === "mouse" && e.target.closest(".app") && e.target.closest(".app").querySelector(".viz"), r = viz && viz.getBoundingClientRect();
    if (r) { viz.classList.add("held"); viz.style.setProperty("--x", Math.max(0, Math.min(100, 100 * (e.clientX - r.left) / r.width)) + "%"); }
  }, { passive: true });
  have.addEventListener("click", function (e) {
    var chip = e.target.closest("button");
    if (!chip) return;
    this.querySelectorAll("button").forEach(function (other) { other.setAttribute("aria-pressed", other === chip); });
    task = chip.dataset.task; sort();
  });
  document.addEventListener("favorites", sort);
  find.addEventListener("input", function () { words = plain(find.value).split(" ").map(stem).filter(Boolean); sort(); order(); });
  more.addEventListener("click", function () { whole = true; sort(); });
  fill(racks[0], ours).then(function () { return fill(racks[1], theirs); }).catch(function () {}).then(function () { if (!tiles.length) shelf.classList.add("down"); }); // the Hub does not answer: what came before stays
})();

// ---- a run ends with its document: while one is under way, or its result waits, the site's other pages open in a frame over it, the address in step ----
var where = function () { return location.pathname.replace(/(index)?(\.html)?$/, ""); }, mine = where(), inside = window.frameElement && frameElement.id === "visit" ? parent : null, frame = null, stays = function () { return false; }, arrive = function () {};
var go = function () { // to what the address names: this page, or another in the frame
  var here = where() === mine;
  if (!here && !stays()) return location.reload();
  if (here && frame) { frame.remove(); frame = null; }
  else if (!here && frame) frame.contentWindow.location.replace(location.href);
  else if (!here) {
    frame = el("iframe"); frame.id = "visit"; frame.title = "KonfAI"; frame.src = location.href;
    frame.addEventListener("load", function () { document.title = frame.contentDocument.title; frame.focus(); });
    document.body.append(frame);
    var over = document.querySelector("dialog:modal"); if (over) over.close();
  }
  [...document.body.children].forEach(function (part) { part.inert = Boolean(frame) && part !== frame && part.localName !== "konfai-jobs"; });
  if (here) arrive();
};
window.visit = function (url) { // the framed page calls it too
  history.pushState({ over: true }, "", url); go();
};
var leave = function (url) { // as a link would
  var a = el("a"); a.href = url; document.body.append(a); a.click(); a.remove();
};
window.addEventListener("popstate", go);
document.addEventListener("click", function (e) {
  var a = e.target.closest("a[href]"), folder = location.pathname.replace(/[^/]*$/, "");
  if (!a || a.target || e.defaultPrevented || e.ctrlKey || e.metaKey || e.shiftKey || !(inside || stays())) return;
  if (!inside && a.hash && a.pathname === location.pathname && a.search === location.search) return;
  e.preventDefault();
  if (a.origin === location.origin && /^([\w-]+(\.html)?)?$/.test(a.pathname.replace(folder, ""))) (inside || window).visit(a.href);
  else window.open(a.href, "_blank", "noopener"); // not a page of the site
});

// ---- an app's images saved in the format the reader picks: KonfAI writes them again in this tab, what the page shows stays as it is ----
var saveAs = function (page) {
  var row = el("div", "tabs"), says = el("small"), kind = function (ext) { return ext === "ome.zarr" ? "omezarr" : ext; }; page.dataset.formats = "";
  var write = async function (ext) {
    var ran = page.ran.inference, given = [Object.values(page.inputs)[0]].flat(), { call } = await import(EDGE), folder = ext === "ome.zarr" ? await showDirectoryPicker({ mode: "readwrite" }) : null; // a store is a folder
    says.textContent = "Writing…";
    for (var path of Object.values(ran.outputs).flat()) {
      var at = path.split("/").slice(5).join("/"), image = given[+(/(?:^|\/)P(\d{3})\//.exec(at) || [0, 0])[1]] ?? "", // case P000 is the first image
        of = String(image.main ?? image.name ?? image).split("/").pop().replace(/\.(nii\.gz|ome\.zarr|[^.]+)$/i, "").replace(/[^\w.-]+/g, "-").replace(/.$/, "$&_"), // a result is named after its image
        [name, stem, had] = /([^/]+?)\.(mha|nii|nii\.gz|nrrd|ome\.zarr)$/.exec(at) || []; if (!name) continue; // a transform has one format
      var files = {}, chain = { Write: { dataset: "./Saved:" + kind(ext) } };
      for (var [file, blob] of Object.entries(ran.files)) if (file === at || file.startsWith(at + "/")) files["Dataset/P000/" + file.slice(at.length - name.length)] = blob;
      var config = { Transformer: { Dataset: { dataset_filenames: ["./Dataset:" + kind(had)], groups_src: { [stem]: { groups_dest: { [stem]: { transforms: chain } } } } } } };
      if (had !== ext) files = (await call("workflow", { files: { ...files, "Transform.yml": new Blob([JSON.stringify(config)]) }, config: "Transform.yml", models: [] })).files;
      files = Object.fromEntries(Object.entries(files).filter(function (one) { return /^(Dataset|Saved)\/P000\//.test(one[0]); }).map(function (one) { return [of + one[0].split("/").slice(2).join("/"), one[1]]; }));
      if (folder) await (await import(EDGE.replace("konfai-elements", "folder"))).saved(folder, files);
      else { var a = el("a"); a.download = of + stem + "." + ext; a.href = URL.createObjectURL(files[a.download]); a.click(); setTimeout(URL.revokeObjectURL, 6e4, a.href); }
    }
    says.textContent = "Saved";
  };
  says.setAttribute("role", "status"); row.style.alignItems = "center"; row.hidden = true; row.append(el("small"));
  ["mha", "nii.gz"].concat(window.showDirectoryPicker ? "ome.zarr" : []).forEach(function (ext) {
    var b = el("button", "", "." + ext); b.type = "button"; b.title = { mha: "ITK, 3D Slicer", "nii.gz": "NIfTI: ITK-SNAP, FSL, Python", "ome.zarr": "OME-Zarr, a folder read by blocks" }[ext]; row.append(b);
    b.onclick = function () { row.inert = true; write(ext).catch(function (error) { says.textContent = error.name === "AbortError" ? "" : error.message; }).finally(function () { row.inert = false; }); };
  });
  page.saving.after(row); page.saving.textContent = "All files"; row.append(page.saving, says);
  new MutationObserver(function () { row.hidden = !page.ran; row.firstChild.textContent = page.pair ? "Save the moved image as" : "Save as"; }).observe(page.saving, { attributes: true }); // set with each result
};

// ---- an app at work, in a window over the gallery: apps.html?app=owner/repository:app#evaluation. Its images and Run on the left, what they give on the right; apps.html#training is a training of one's own ----
var desk = document.getElementById("app");
if (desk) (function () {
  var q = function (s) { return desk.querySelector(s); }, cmd = q(".cmd"), tools = q(".tools"), bare = tools.cloneNode(true), page, tuner, score, jobs = null, workflow = q("konfai-workflow"), trained = q(".trained"), keep = q(".keep"), which = q(".which"), uses = q(".uses");
  var CHAIN = { inference: "inference", evaluation: "inference evaluation", uncertainty: "inference uncertainty" }, OWN = { task: "app", title: "Your own network", line: "A configuration, a network in YAML, a folder of scans: it learns in this tab." };
  var NEEDS = [...q(".needs").childNodes], ref = "", preset = null, app = null, card = [], task = "", way = "terminal", from = "weights", loaded = null, blocked = false, alone = false, given = null, after = 0, title = document.title;
  var does = function (app, task) { return task === "inference" || (task === "training" ? app.trains && app.task !== "registration" : app.offers.includes(task)); };
  var kept = function (part) { return part.running || jobs && jobs.has(part); };
  var take = function (next) { // an app's own elements: another app opens beside the one that runs, or whose result waits
    var all = [...desk.querySelectorAll(".tools")], its = all.filter(function (one) { return one.dataset.ref === next; })[0] || ([...tools.children].some(kept) ? bare.cloneNode(true) : tools);
    all.forEach(function (one) { if (one !== its && ![...one.children].some(kept)) one.remove(); else one.hidden = one !== its; });
    if (!its.isConnected) tools.isConnected ? tools.after(its) : q(".what").after(its);
    tools = its; tools.dataset.ref = next; page = q(".tools:not([hidden]) .run"); score = q(".tools:not([hidden]) .score"); tuner = q(".tools:not([hidden]) konfai-fine-tuning");
  };
  take("");
  var known = function (app, name) { return /^[\w.-]+$/.test(name) && Object.hasOwn(app.said.presets || {}, name) ? name : ""; }; // a preset of its app.json, by a name that a command can hold
  var full = function () { return app.ref + (app.preset ? "#" + app.preset : ""); };
  var show = function () { // the task, where it runs, and what that takes
    var own = app === OWN, asked = location.hash.slice(1), pair = app.task === "registration", scratch, ready, lines, runs;
    task = own ? "training" : asked in CHAIN || asked === "training" ? asked : "inference"; if (!own && !does(app, task)) task = "inference";
    ready = own || (task === "training" ? app.tunes : app.browser);
    runs = ready && !blocked && "Suspending" in WebAssembly; // JSPI, by which the engine waits on the graphics card
    if (task === "training" && way === "slicer" || way === "page" && !(app.browser && task in CHAIN)) way = "terminal";
    scratch = task === "training" && from === "scratch" && way === "terminal"; lines = own ? null : pair && !flat(app) ? COMMANDS.pair(app) : COMMANDS.app(app);
    desk.dataset.task = own ? "own" : task; if (desk.dataset.runs !== String(runs)) { desk.dataset.runs = runs; cmd.open = !runs; } cmd.dataset.way = way; desk.dataset.alone = alone && task === "evaluation";  q(".needs").hidden = runs || !ready && task !== "training"; if (!blocked) q(".needs").replaceChildren(...ready ? NEEDS : [el("b", "", "It trains on your computer, from a terminal"), " The dataset is a folder per case, with a file for each name under groups_src in the app's Config.yml, such as Dataset/CASE_001/" + (Object.keys(app.said.inputs || {})[0] || "CT") + ".mha."]); q(".what").hidden = pair; // a registration is scored with the transform it just gave
    if (desk.open) document.title = app.title + (own ? "" : " · " + task) + " · KonfAI Apps";
    uses.querySelectorAll("a").forEach(function (a) { a.hidden = own || !does(app, a.dataset.task); if (a.dataset.task === task) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current"); });
    cmd.querySelectorAll("[data-way]").forEach(function (b) { b.hidden = b.dataset.way === "slicer" ? task === "training" : b.dataset.way === "page" ? !(app.browser && task in CHAIN) : b.dataset.way === "python" && own; b.setAttribute("aria-pressed", b.dataset.way === way); });
    desk.querySelectorAll("[data-alone]").forEach(function (b) { b.setAttribute("aria-pressed", b.dataset.alone === String(alone)); });
    cmd.querySelectorAll("[data-from]").forEach(function (b) { b.setAttribute("aria-pressed", b.dataset.from === from); });
    var code = q("pre code"), python = way === "python" && !own;
    code.textContent = own ? "pip install konfai huggingface_hub\nhf download " + EXAMPLE.replace("datasets/", "") + ' --repo-type dataset --include "' + FOLDER + '*" --local-dir .\ncd ' + FOLDER + "\nkonfai TRAIN --config Config.yml --gpu 0" : way === "page" ? embedded(app.ref + (app.preset ? "#" + app.preset : ""), task === "inference" ? "" : CHAIN[task]) : python ? "# pip install " + lines.pip + "\n" + lines[task][1] + "\n    # the result is under output/, the scores under evaluation/" : "pip install " + (scratch ? "konfai huggingface_hub" : lines.pip) + "\n# no graphics card: add --extra-index-url https://download.pytorch.org/whl/cpu to it, a much smaller download\n" + lines[scratch ? "scratch" : task][0];
    if (!python) code.replaceChildren(...code.textContent.split(/(\s)/).map(function (w) { return w.trim() ? el("span", "", w) : w; })); // a word is never cut: "-o" stays whole
    q("[data-for=slicer] a").href = "https://github.com/vboussot/" + (pair && !flat(app) ? "SlicerImpactReg#-quick-start-in-slicer" : "SlicerKonfAI#-quick-start"); q("[data-for=slicer] b").textContent = pair && !flat(app) ? "ImpactReg" : "KonfAI";
    var home = app.ref && app.ref.split(":"); q("[data-for=files]").hidden = own || pair || task !== "inference" || way !== "terminal";
    if (home) [q("[data-for=files] .get").textContent, q("[data-for=files] .put").textContent, q("[data-for=files] .was").textContent] = ["hf download " + home[0] + ' --include "' + home[1] + '/*" --local-dir .', "./" + home[1], app.ref];
    var now = app, says = q(".weighs"); says.hidden = true;
    if (runs) { here(); if (!own) weight(app).then(function (bytes) { // before an image is given
      if (now !== app || bytes < 1e6) return;
      says.textContent = (bytes < 1e9 ? Math.round(bytes / 1e6) + " MB" : (bytes / 1e9).toFixed(1) + " GB") + " of models, downloaded once"; says.hidden = desk.dataset.runs !== "true";
    }); }
  };
  var terms = function () { // the app's own license when its folder holds one, else its repository's
    var by = q(".by"), code = String(app.said.source || ""); by.textContent = app.said.paper ? "By " + app.said.paper + " · " : ""; if (/^https:/.test(code)) { var link = el("a", "", "Their code ↗"); link.href = code; by.append(link, " · "); }
    if (app.gathered) { var scores = el("a", "", "Its results on FidOpt ↗"); scores.href = "https://fidopt.io/#/method/" + app.ref.replace(/[/:]/g, "--"); by.append(scores, " · "); }
    var a = q(".terms > a"); a.href = HUB + app.ref.replace(":", app.licensed ? "/blob/main/" : "/tree/main/") + (app.licensed ? "/LICENSE" : ""); var own = String(app.said.license || (app.license === "other" ? "" : app.license));
    a.textContent = own ? "License: " + own.split(" AND ").map(function (part) { return part === "LicenseRef-no-license" ? "a part without a stated license" : spoken(part); }).join(" + ") : "Its license"; q(".note").textContent = app.said.license_note ? ". " + String(app.said.license_note).replace(/\.$/, "") : "";
    var fed = q(".fed"), now = app, data = String(app.said.training_license || "NONE").split(" AND ").filter(function (part) { return !/^(NONE|NOASSERTION)$/.test(part); }); fed.hidden = true;
    licenses().catch(function () { licenses.asked = null; }).then(function (known) { // the parts of its training data's license that do not leave any use, as FidOpt marks them; each by its name when the list cannot be read
      var closed = data.filter(function (part) { return !known || (known[part] || {}).use !== "open"; }), says = fed.firstElementChild; if (now !== app) return;
      fed.hidden = !closed.length; says.textContent = known ? "Trained on restricted data" : "Trained on data under " + closed.map(spoken).join(" + "); says.title = closed.map(function (part) { return ((known || {})[part] || {}).name || part; }).join(", ");
    });
  };
  var finds = function () { // the structures it writes, before any run
    var names = Object.values(app.said && app.said.terminology || {}).map(function (t) { return String(t.name).replace(/_/g, " "); }), box = q(".finds");
    box.hidden = names.length < 2; box.open = false; box.firstElementChild.textContent = "The " + names.length + " structures it finds"; box.lastElementChild.textContent = names.sort().join(", ");
  };
  cmd.firstElementChild.addEventListener("click", function () { setTimeout(function () { if (cmd.open) cmd.scrollIntoView({ block: "nearest" }); }); });
  var here = function () { // KonfAI Edge's elements, loaded once: the app keeps its image and what it made from a task to the next
    loaded = loaded || import(EDGE).then(watch).catch(function (error) { blocked = true; q(".needs").replaceChildren(el("b", "", "KonfAI Edge could not be loaded in this page"), " Load the page again, or use one of the ways below."); show(); throw error; });
    loaded.then(function () { desk.querySelectorAll("konfai-app:not([data-formats])").forEach(saveAs); }).catch(function () {});
    var now = app; if (now === OWN) { given = given || loaded.then(example).catch(function () {}); return; }
    loaded.then(function () {
      if (now !== app) return;
      if (!page.running && CHAIN[task]) page.setAttribute("chain", CHAIN[task]);
      else if (page.running) { clearTimeout(after); after = setTimeout(function () { if (desk.open) here(); }, 500); } // a run keeps its steps; the task chosen meanwhile is the next one's
      [page, tuner, score].forEach(function (part) { if (!part.running) part.dataset.title = called(app) + (app.preset ? " · " + app.preset.replace(/_/g, " ") : ""); }); // as the runs' list tells them apart
      [page].concat(app.tunes ? tuner : [], app.offers.includes("evaluation") && app.task !== "registration" ? score : []).forEach(function (part) { if (tools.dataset.at !== full() && !part.running) { part.removeAttribute("ref"); part.setAttribute("ref", full()); } }); // set again even when alike: a preset chosen in it goes
      tools.dataset.at = full();
      if (app.said.protocols) page.setAttribute("prompts", asks(app.said)); // clicks, a box or both, on the image
    }).catch(function () {});
  };
  desk.addEventListener("preset", function (e) { // chosen in the app's element: the address and the commands follow
    if (!app || !page.contains(e.target)) return;
    app.preset = known(app, e.detail.preset); tools.dataset.at = full(); history.replaceState(history.state, "", address(app, task)); show();
  });
  var fav = star(function () { return app && app !== OWN ? [app].concat(card) : []; }); which.after(fav);
  var longer = function (said) { // the app's description, folded under its sentence
    var fold = q(".longer"), whole = rich(parsed(said && said.description), document.createDocumentFragment());
    if (!said) fold.open = false; fold.hidden = !whole.textContent.trim() || whole.textContent === said.short_description; fold.lastElementChild.replaceChildren(whole);
  };
  var put = function (next) { // an app: its name, its picture
    app = next; fav.hidden = app === OWN; if (app !== OWN) fav.say(); from = "weights"; if (app !== OWN) take(app.ref); alone = Boolean(kept(score) && !kept(page)); desk.className = HUES[app.task]; q("h2").textContent = app.title; q(".says").textContent = app.said && app.said.short_description || app.line; longer(app.said); q(".wait").hidden = true; q(".desk").hidden = false;
    which.hidden = card.length < 2; which.replaceChildren(...card.map(function (one) { return new Option(one.pick, one.ref, false, one === app); }));
    if (app !== OWN) { q(".face").replaceChildren(draw(app.preview ? app : card.filter(function (one) { return one.preview; })[0] || app)); q(".hub").href = HUB + app.ref.replace(":", "/tree/main/"); }
    q(".hub").hidden = q(".terms").hidden = app === OWN; if (app !== OWN) terms(); finds(); show();
  };
  var find = function (asked) { // its repository first, then the same method's models in another one
    var home = asked.split(":")[0], read = function (whose) { return cards(whose).then(function (all) {
      var found = all.filter(function (one) { return one.some(function (app) { return app.ref === asked; }); })[0];
      if ((asked === ref || card.some(function (app) { return app.ref === asked; })) && found && found.length > card.length) { found.forEach(function (app) { if (app.ref === asked && preset) app.preset = known(app, preset); }); card = !app || found.includes(app) ? found : found.map(function (one) { return plain(one.pick) === plain(app.pick) ? app : one; }); put(app || card.filter(function (app) { return app.ref === asked; })[0]); }
    }); };
    read(function (model) { return model.id === home; }).then(function () {
      if (asked !== ref) return;
      if (!app) throw 0;
      return read(function (model) { return ours(model) && (model.id === home || model.cardData && model.cardData.title === app.title || model.apps.some(function (name) { return name.startsWith(app.title + "_"); })); });
    }).catch(function () { if (asked === ref && !app) q(".wait").textContent = asked + " is not on Hugging Face, or Hugging Face does not answer."; });
  };
  var route = function () { // what the address opens: an app, a training of one's own, or the gallery alone
    var asked = new URLSearchParams(location.search); ref = asked.get("app"); preset = asked.get("preset");
    if (!ref && location.hash !== "#training") return desk.close();
    if (!desk.open) desk.showModal();
    if (!ref) { card = []; return put(OWN); }
    if (app && app.ref === ref) { if (!page.running) app.preset = known(app, preset); return show(); }
    app = null; card = []; q("h2").textContent = ref.split(":").pop(); q(".says").textContent = ""; longer(); q(".wait").textContent = "Reading the app on Hugging Face…"; q(".wait").hidden = false; q(".desk").hidden = which.hidden = fav.hidden = true; uses.querySelectorAll("a").forEach(function (a) { a.hidden = true; });
    find(ref);
  };
  var parts = function () { return [...desk.querySelectorAll("konfai-app, konfai-evaluation, konfai-fine-tuning, konfai-workflow")]; };
  window.addEventListener("beforeunload", function (e) { if (parts().some(function (part) { return part.running; })) e.preventDefault(); }); // a run ends with its page: the browser asks
  var watch = function () { // the runs under way, at the bottom right of every page
    import(EDGE).then(function (edge) { edge.drops(desk, function (from) { if (task !== "training") (alone ? score : page).take(from); }); }); // dropped anywhere in the window
    return import(EDGE.replace("elements", "jobs")).then(function () {
      jobs = document.createElement("konfai-jobs"); document.body.append(jobs); stays = function () { return parts().some(kept); };
      jobs.addEventListener("open", function (e) {
        var part = e.detail.element, its = part.closest(".tools"), to = its ? address({ ref: its.dataset.ref, preset: (its.dataset.at || "").split("#")[1] }, part.matches(".score") ? "evaluation" : part.matches(".run") ? part.getAttribute("chain").split(" ").pop() : "training") : "apps.html#training"; e.preventDefault();
        if (!desk.open) visit(to); else { history.replaceState(history.state, "", to); go(); }
        if (its && app && app.ref === its.dataset.ref) { alone = part === score; show(); }
      });
    });
  };
  desk.addEventListener("result", function () { q(".weighs").hidden = true; }); // its models are kept now, and the app says so
  arrive = function () { if (!desk.open) document.title = title; route(); };
  desk.querySelector(".what").addEventListener("click", function (e) { var b = e.target.closest("button"); if (b) { alone = b.dataset.alone === "true"; show(); } });
  shelf.addEventListener("click", function (e) { // Back closes the window: its address is one step after the gallery's
    var a = e.target.closest('a[href^="apps.html"]');
    if (a && !e.ctrlKey && !e.metaKey && !e.shiftKey) { e.preventDefault(); history.pushState({ over: true }, "", a.getAttribute("href")); route(); }
  });
  desk.addEventListener("close", function () { // the app keeps its image, and a run goes on
    if (desk.open || where() !== mine) return; // opened again since, or another page is over it
    document.title = title; ref = "";
    if (!location.search && !location.hash) return;
    if (history.state && history.state.over) history.back(); else history.replaceState(null, "", location.pathname);
  });
  q(".else").onclick = function (e) { e.preventDefault(); cmd.open = true; cmd.scrollIntoView({ block: "center" }); cmd.firstElementChild.focus({ preventScroll: true }); };
  uses.addEventListener("click", function (e) { var a = e.target.closest("a"); if (a) { e.preventDefault(); history.replaceState(history.state, "", a.getAttribute("href")); show(); } }); // Back leaves the app, not the task
  which.addEventListener("change", function () { // another model of the method, on the same images
    var next = card[which.selectedIndex], held = { inputs: Object.values(page.inputs || {}), references: Object.values(page.evaluation && page.evaluation.references || {}) };
    ref = next.ref; history.replaceState(history.state, "", address(next, does(next, task) ? task : "inference")); put(next);
    if (held.inputs.length && loaded) loaded.then(function () { if (app === next && !page.running) page.case = held; }).catch(function () {});
  });
  cmd.addEventListener("click", function (e) { var b = e.target.closest(".as button"); if (b) { if (b.dataset.from) from = b.dataset.from; else way = b.dataset.way; show(); } });

  // a training of one's own: the example's folder on Hugging Face, or the reader's, then the app its App/ makes of the checkpoint, run on the scan held out
  var files = {}, model, example = function () {
    var before = workflow.files;
    return fetch(HUB + "api/" + EXAMPLE + "/tree/main/" + FOLDER.slice(0, -1) + "?recursive=true", quiet).then(answer).then(function (found) {
      found.forEach(function (f) { if (f.type === "file") files[f.path.slice(FOLDER.length)] = HUB + EXAMPLE + "/resolve/main/" + f.path; });
      if (workflow.files === before) workflow.files = files; // not over a folder chosen meanwhile
    }).catch(function () {}); // without it, the reader chooses a folder
  };
  workflow.addEventListener("result", function (e) {
    var now = workflow.files, last = Object.keys(e.detail.files).filter(function (path) { return /^Checkpoints\/.*\/\d[^/]*$/.test(path); }).sort().pop();
    if (!last || !files["App/app.json"] || now["App/app.json"] !== files["App/app.json"]) return; // a folder of the reader's
    Promise.all(["App/app.json", "App/Prediction.yml", "App/Evaluation.yml", "UNet.yml"].map(function (path) { // the network as the reader left it
      var name = path.split("/").pop(), file = now[path];
      return (file instanceof Blob ? Promise.resolve(file) : fetch(file, quiet).then(function (r) { return r.blob(); })).then(function (blob) { return [name, new File([blob], name)]; });
    })).then(function (app) {
      if (workflow.files !== now) return; // another folder meanwhile
      trained.hidden = false; keep.hidden = !("showDirectoryPicker" in window);
      model = Object.fromEntries(app.concat([["PELVIS.safetensors", e.detail.files[last]]]));
      trained.app = { name: "pelvis", files: model };
      trained.case = { inputs: [files[HELD_OUT + "CT.mha"]], references: [files[HELD_OUT + "SEG.mha"]] };
    });
  });
  keep.querySelector("button").onclick = function () { import(EDGE).then(function (edge) { edge.savedIn(Object.fromEntries(Object.entries(model).map(function (f) { return ["pelvis/" + f[0], f[1]]; }))); }); };
  trained.addEventListener("case", function () { trained.run().catch(function () {}); trained.scrollIntoView({ behavior: still ? "auto" : "smooth" }); });

  route();
})();

// ---- KonfAI Edge's page: the two lines another page takes ----
var embed = document.querySelector("#embed code");
if (embed) embed.textContent = embedded("VBoussot/TotalSegmentator-KonfAI:total");

// ---- the reading line in the bar, the thread through the chapters, and the light under the pointer on a card ----
var page = document.documentElement, ticking = false, tale = document.getElementById("tale"), chapters = tale ? [...tale.querySelectorAll(".ch")] : [];
var read = function () {
  ticking = false;
  var max = page.scrollHeight - innerHeight;
  page.style.setProperty("--read", max > 0 ? Math.min(1, scrollY / max).toFixed(4) : 0);
  if (!tale) return;
  var eye = innerHeight * 0.5, told = tale.querySelector(".thread").getBoundingClientRect(); // the thread is lit down to the middle of the window
  tale.style.setProperty("--told", Math.max(0, Math.min(1, (eye - told.top) / told.height)).toFixed(4));
  chapters.forEach(function (ch, i) {
    var top = ch.getBoundingClientRect().top, next = chapters[i + 1];
    ch.classList.toggle("seen", top < eye); ch.classList.toggle("on", top < eye && !(next && next.getBoundingClientRect().top < eye));
  });
};
addEventListener("scroll", function () { if (!ticking) { ticking = true; requestAnimationFrame(read); } }, { passive: true });
read();
document.addEventListener("pointermove", function (e) {
  var card = e.target.closest && e.target.closest(".k-card, .stage");
  if (!card) return;
  var r = card.getBoundingClientRect();
  card.style.setProperty("--mx", e.clientX - r.left + "px"); card.style.setProperty("--my", e.clientY - r.top + "px");
}, { passive: true });
