let currentSession = null;
let pollTimer = null;
let progressSource = null;

function $(id) { return document.getElementById(id); }

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function browseFolderInto(inputId) {
  if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.select_folder === "function") {
    try {
      const selected = await window.pywebview.api.select_folder();
      if (selected) $(inputId).value = selected;
    } catch (e) {
      $("startStatus").textContent = `选择文件夹失败: ${e.message || e}`;
    }
  } else {
    $("startStatus").textContent = "请在桌面窗口中使用浏览按钮，或直接粘贴文件夹绝对路径";
  }
}

$("btnBrowseInput").addEventListener("click", () => browseFolderInto("inputDir"));
$("btnBrowseOutput").addEventListener("click", () => browseFolderInto("outputDir"));
$("btnPresetTight").addEventListener("click", () => { $("clusterThreshold").value = "0.15"; });
$("btnPresetDefault").addEventListener("click", () => { $("clusterThreshold").value = "0.28"; });

async function api(path, method = "GET", body = null) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (body !== null) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function switchTab(tab) {
  document.querySelectorAll(".nav-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === `tab-${tab}`));
}

document.querySelectorAll(".nav-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    switchTab(btn.dataset.tab);
    if (["review", "bridge", "ranking"].includes(btn.dataset.tab)) loadSession();
  });
});

async function loadSession() {
  const data = await api("/api/session");
  currentSession = data;
  if (data.prompt_template && !$("promptBox").value) {
    $("promptBox").value = data.prompt_template;
  }
  if (!data.loaded) return;
  renderRejects(data.rows);
  renderSceneFilter(data.scenes);
  renderRanking(data.rows);
}

function renderRejects(rows) {
  const rejected = rows.filter(r => r.is_rejected);
  $("rejectSummary").textContent = `待复核废片：${rejected.length} 张`;
  const grid = $("rejectGrid");
  grid.innerHTML = "";
  rejected.forEach(r => {
    const card = document.createElement("div");
    card.className = "photo-card";
    const tags = (r.reject_reasons || []).map(t => `<span class="badge reject">${escapeHtml(t)}</span>`).join("");
    card.innerHTML = `
      <img src="/api/preview/${encodeURIComponent(r.uid)}" loading="lazy" alt="${escapeHtml(r.photo_id)}" />
      <div class="photo-meta">
        <div><strong>${escapeHtml(r.photo_id)}</strong> ${tags}</div>
        <div class="status-text">${escapeHtml(r.scene_id)} · ${escapeHtml(r.pair_status)}</div>
        <button class="btn small" data-uid="${escapeHtml(r.uid)}" data-rescued="${r.rescued ? 1 : 0}">
          ${r.rescued ? "已救回（点击取消）" : "一键救回"}
        </button>
      </div>`;
    card.querySelector("button").addEventListener("click", async (e) => {
      const uid = e.target.dataset.uid;
      const next = e.target.dataset.rescued !== "1";
      await api(`/api/photos/${uid}/rescue`, "POST", { rescued: next });
      loadSession();
    });
    grid.appendChild(card);
  });
}

function renderSceneFilter(scenes) {
  const sel = $("sceneFilter");
  const prev = sel.value;
  sel.innerHTML = '<option value="">全部场景</option>';
  scenes.forEach(s => {
    const opt = document.createElement("option");
    opt.value = s.scene_id;
    opt.textContent = `${s.scene_id} (${s.photo_count})`;
    sel.appendChild(opt);
  });
  sel.value = prev;
}

function renderRanking(rows) {
  const filter = $("sceneFilter").value;
  const list = rows
    .filter(r => (!r.is_rejected || r.rescued) && (!filter || r.scene_id === filter))
    .sort((a, b) => (b.total_score ?? -1) - (a.total_score ?? -1));
  const grid = $("rankingGrid");
  grid.innerHTML = "";
  list.forEach(r => {
    const card = document.createElement("div");
    card.className = "photo-card";
    const fixBadge = r.fixable ? `<span class="badge fix">可微调: ${escapeHtml(r.fix_tip || "裁剪")}</span>` : "";
    const lockBadge = r.locked_include
      ? '<span class="badge lock-in">已锁定入选</span>'
      : (r.locked_exclude ? '<span class="badge lock-out">已锁定排除</span>' : "");
    card.innerHTML = `
      <img src="/api/preview/${encodeURIComponent(r.uid)}" loading="lazy" alt="${escapeHtml(r.photo_id)}" />
      <div class="photo-meta">
        <div><strong>${escapeHtml(r.photo_id)}</strong> <span class="badge score">${(r.total_score ?? 0).toFixed(1)}</span> ${fixBadge} ${lockBadge}</div>
        <div class="status-text">构${r.comp_score ?? "-"} / 光${r.light_score ?? "-"} / 情${r.expr_score ?? "-"}</div>
        <div class="status-text">${escapeHtml(r.reason || "")}</div>
        <div class="lock-actions">
          <button class="btn small btn-lock-in">${r.locked_include ? "取消入选锁" : "锁定入选"}</button>
          <button class="btn small btn-lock-out">${r.locked_exclude ? "取消排除锁" : "锁定排除"}</button>
        </div>
      </div>`;
    card.querySelector(".btn-lock-in").addEventListener("click", async () => {
      await api(`/api/photos/${encodeURIComponent(r.uid)}/lock`, "POST", {
        locked_include: !r.locked_include,
        locked_exclude: false,
      });
      loadSession();
    });
    card.querySelector(".btn-lock-out").addEventListener("click", async () => {
      await api(`/api/photos/${encodeURIComponent(r.uid)}/lock`, "POST", {
        locked_include: false,
        locked_exclude: !r.locked_exclude,
      });
      loadSession();
    });
    grid.appendChild(card);
  });
}

function applyProgressSnapshot(p) {
  $("progStage").textContent = p.stage;
  $("progPercent").textContent = `${p.percent}%`;
  $("progBar").style.width = `${p.percent}%`;
  $("progMsg").textContent = p.message;
}

function startPolling() {
  if (progressSource) { progressSource.close(); progressSource = null; }
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }

  if (typeof EventSource !== "undefined") {
    progressSource = new EventSource("/api/tasks/stream");
    progressSource.onmessage = async (ev) => {
      try {
        const p = JSON.parse(ev.data);
        applyProgressSnapshot(p);
        if (!p.running && ["done", "error", "idle"].includes(p.stage)) {
          progressSource.close();
          progressSource = null;
          await loadSession();
        }
      } catch (_e) {}
    };
    progressSource.onerror = () => {
      if (progressSource) { progressSource.close(); progressSource = null; }
      startFallbackPolling();
    };
    return;
  }
  startFallbackPolling();
}

function startFallbackPolling() {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    try {
      const p = await api("/api/tasks/progress");
      applyProgressSnapshot(p);
      if (!p.running) {
        clearInterval(pollTimer);
        pollTimer = null;
        await loadSession();
      }
    } catch (_e) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }, 500);
}

$("btnStart").addEventListener("click", async () => {
  const input_dir = $("inputDir").value.trim();
  if (!input_dir) {
    $("startStatus").textContent = "请先填写源照片目录路径";
    return;
  }
  try {
    await api("/api/tasks/start", "POST", {
      input_dir,
      output_dir: $("outputDir").value.trim() || null,
      recursive: $("recursive").checked,
      gap_minutes: Number($("gapMinutes").value) || 120,
      cluster_threshold: Number($("clusterThreshold").value) || 0.28,
      enable_burst_dedup: $("burstDedup").checked,
    });
    $("startStatus").textContent = "任务已启动...";
    switchTab("review");
    startPolling();
  } catch (e) {
    $("startStatus").textContent = `启动失败: ${e.message}`;
  }
});

$("btnDispose").addEventListener("click", async () => {
  try {
    const res = await api("/api/rejects/dispose", "POST", { mode: $("disposeMode").value });
    $("rejectSummary").textContent = `已处置 ${res.selected_count} 组（移动 ${res.moved_files} / 回收站 ${res.trashed_files}）`;
  } catch (e) {
    $("rejectSummary").textContent = `处置失败: ${e.message}`;
  }
});

$("btnExportSheets").addEventListener("click", async () => {
  try {
    const res = await api("/api/contact-sheet/export", "POST", {
      grid_cols: Number($("gridCols").value) || 3,
      grid_rows: Number($("gridRows").value) || 3,
      batch_limit: Number($("batchLimit").value) || 10,
    });
    $("promptBox").value = res.prompt_text;
    $("exportStatus").textContent = `已生成 ${res.total_sheets} 张拼图（${res.batch_count} 批，共 ${res.total_candidates} 张候选）`;
    try { await api("/api/contact-sheet/open", "POST"); } catch (_e) {}
  } catch (e) {
    $("exportStatus").textContent = `导出失败: ${e.message}`;
  }
});

$("btnOpenSheets").addEventListener("click", async () => {
  try { await api("/api/contact-sheet/open", "POST"); } catch (e) { $("exportStatus").textContent = e.message; }
});

$("btnCopyPrompt").addEventListener("click", async () => {
  await navigator.clipboard.writeText($("promptBox").value || "");
  $("exportStatus").textContent = "提示词已复制到剪贴板";
});

$("btnParseResults").addEventListener("click", async () => {
  try {
    const res = await api("/api/results/parse", "POST", { raw_text: $("llmPaste").value });
    $("parseStatus").textContent =
      `格式: ${res.detected_format} | 匹配 ${res.matched_count} 张 / 覆盖 ${res.updated_count} 张` +
      (res.missing_ids.length ? ` | 缺失: ${res.missing_ids.join(", ")}` : " | 全部已覆盖！");
    loadSession();
  } catch (e) {
    $("parseStatus").textContent = `解析失败: ${e.message}`;
  }
});

$("btnRefreshRanking").addEventListener("click", loadSession);
$("sceneFilter").addEventListener("change", () => currentSession && renderRanking(currentSession.rows));

$("btnArchive").addEventListener("click", async () => {
  try {
    const res = await api("/api/archive/execute", "POST", {
      default_top_n: Number($("topN").value) || 3,
      transfer_mode: $("transferMode").value,
      file_mode: $("fileMode").value,
      remainder_mode: $("remainderMode").value,
      include_fixable: $("includeFixable").checked,
    });
    $("archiveStatus").textContent =
      `归档完成：入选 ${res.selected_count} 组（复制 ${res.copied_files} / 移动 ${res.moved_files} / 回收站 ${res.trashed_files}）→ ${res.output_dir}`;
  } catch (e) {
    $("archiveStatus").textContent = `归档失败: ${e.message}`;
  }
});

$("btnUndo").addEventListener("click", async () => {
  try {
    const res = await api("/api/archive/undo", "POST");
    $("archiveStatus").textContent = `已撤销：恢复移动 ${res.restored_moves} 个文件，移除复制 ${res.removed_copies} 个文件。`;
  } catch (e) {
    $("archiveStatus").textContent = `撤销失败: ${e.message}`;
  }
});

// Path B: OpenAI-compatible Vision API / Local Ollama
$("btnOllamaPreset").addEventListener("click", () => {
  $("apiBaseUrl").value = "http://127.0.0.1:11434/v1";
  $("apiKey").value = "ollama";
  $("apiModel").value = "qwen2.5vl:7b";
  $("apiStatus").textContent = "已填入本地 Ollama 预设（请先勾选授权复选框后再测试或运行）";
});

$("btnApiTest").addEventListener("click", async () => {
  $("apiStatus").textContent = "正在测试接口连通性...";
  try {
    const res = await api("/api/scorer-api/test", "POST", {
      base_url: $("apiBaseUrl").value.trim(),
      api_key: $("apiKey").value.trim(),
      model_name: $("apiModel").value.trim(),
      consent_upload: $("apiConsent").checked,
    });
    $("apiStatus").textContent = `连通成功：${res.endpoint}（回复：${res.reply || "OK"}）`;
  } catch (e) {
    $("apiStatus").textContent = `测试失败: ${e.message}`;
  }
});

$("btnApiRun").addEventListener("click", async () => {
  $("apiStatus").textContent = "正在批量送审拼图并回填评分（已评分的拼图将自动断点跳过）...";
  try {
    const res = await api("/api/scorer-api/run", "POST", {
      base_url: $("apiBaseUrl").value.trim(),
      api_key: $("apiKey").value.trim(),
      model_name: $("apiModel").value.trim(),
      consent_upload: $("apiConsent").checked,
      grid_cols: Number($("gridCols").value) || 3,
      grid_rows: Number($("gridRows").value) || 3,
      skip_already_scored: true,
    });
    const partialInfo = res.partial_sheets ? ` / 部分缺失 ${res.partial_sheets}` : "";
    $("apiStatus").textContent =
      `API 精排完成：共 ${res.total_sheets} 张拼图（完整完成 ${res.completed_sheets}${partialInfo} / 断点跳过 ${res.skipped_sheets} / 失败 ${res.failed_sheets}），` +
      `回填 ${res.matched_photos} 张` +
      (res.missing_ids.length ? `，仍缺失：${res.missing_ids.join(", ")}` : "，全部完成！");
    loadSession();
  } catch (e) {
    $("apiStatus").textContent = `API 精排失败: ${e.message}`;
  }
});
