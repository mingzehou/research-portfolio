const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const labels = { machine_service:"农机售后", pesticide_label:"登记标签核验", safety_incident:"安全事件", trial_record:"研发试验", parts_sales:"配件与库存", sales_support:"销售服务", product_complaint:"质量投诉", general_agriculture:"农业咨询", maintenance_planning:"保养计划", warranty_intake:"保修受理", sprayer_calibration:"喷雾校准", batch_traceability:"批次追溯", sales_return:"退换申请" };
const riskNames = { critical:"紧急", high:"高", medium:"关注", low:"常规" };
const retrievalMode = (mode) => mode === "hashed-bow" ? "本地哈希向量" : mode === "hashed-bow-fallback" ? "Embedding 故障，已降级" : `Embedding · ${mode || "未知"}`;
const views = { overview:"服务总览", assistant:"智能接待", cases:"服务工单", equipment:"机具与备件", products:"植保产品", trials:"田间试验", knowledge:"知识与标签", traces:"运行追踪", evals:"场景评测", tools:"接口与工具", audit:"审计记录" };
let lastResult = null;
let caseItems = [];
let caseFilter = "all";
let agricultureConversationId = localStorage.getItem("longshang-agri-conversation") || "";

async function api(path, options = {}) {
  const headers = { "Content-Type":"application/json", ...(options.headers || {}) };
  const token = sessionStorage.getItem("longshang-token");
  if (token) headers.Authorization = `Bearer ${token}`;
  const response = await fetch(`/api/v1${path}`, { ...options, headers });
  const body = await response.json().catch(() => ({}));
  if (response.status === 401) {
    const entered = window.prompt("此操作需要管理令牌，请输入工作区 Token");
    if (entered) { sessionStorage.setItem("longshang-token", entered); return api(path, options); }
  }
  if (!response.ok) throw new Error(body.detail?.message || body.detail?.code || body.error?.message || `请求失败 (${response.status})`);
  return body;
}
function toast(message, bad = false) { const node = $("#toast"); node.textContent = message; node.classList.toggle("toast-error", bad); node.classList.add("show"); clearTimeout(toast.timer); toast.timer = setTimeout(() => node.classList.remove("show"), 3200); }
function go(name) { if (!views[name]) name = "overview"; location.hash = name; showView(name); }
function showView(name) {
  $$(".view").forEach((node) => node.classList.toggle("active-view", node.id === `view-${name}`));
  $$(".nav-link").forEach((node) => node.classList.toggle("active", node.dataset.view === name));
  $("#page-title").textContent = views[name] || views.overview;
}
function date(value) { if (!value) return "—"; const parsed = new Date(value); return Number.isNaN(parsed.valueOf()) ? String(value) : parsed.toLocaleString("zh-CN", { dateStyle:"medium", timeStyle:"short" }); }
function safeLink(url) { try { const parsed = new URL(url); return parsed.protocol === "https:" ? parsed.href : ""; } catch { return ""; } }
function sourceLink(source) { const href = safeLink(source?.url || source?.source_url || source?.approved_label_url); return href ? `<a href="${esc(href)}" target="_blank" rel="noreferrer">查看原文 ↗</a>` : ""; }
function empty(message) { return `<div class="empty-state">${esc(message)}</div>`; }
function caseCard(item) { const risk = item.priority === "urgent" ? "urgent" : item.priority === "high" ? "high" : "normal"; return `<article class="activity-item"><span class="activity-mark ${risk}">${risk === "urgent" ? "!" : "农"}</span><div class="activity-copy"><strong>${esc(item.title || item.summary || item.id)}</strong><p>${esc(item.summary || item.intent || "服务请求")} · ${esc(item.equipment_id || item.registration_id || item.id)}</p></div><span class="case-status ${risk}">${esc(item.status === "open" ? "待跟进" : item.status || "已登记")}</span></article>`; }
function renderCases(items, target = "#case-table") {
  const node = $(target); if (!items?.length) { node.innerHTML = empty(target === "#case-table" && caseItems.length ? "没有匹配的工单，请调整关键词或筛选条件。" : "队列里还没有服务工单。可以从智能接待提交一个样例请求。"); return; }
  if (target === "#assistant-cases") { node.innerHTML = items.slice(0, 12).map((c) => `<button class="conversation-item" data-case-detail="${esc(c.id)}"><span class="conversation-mark">${c.priority === "urgent" ? "!" : "农"}</span><span><strong>${esc(c.title || c.id)}</strong><small>${esc(date(c.created_at))} · ${esc(c.status || "open")}</small></span></button>`).join(""); return; }
  node.innerHTML = `<div class="table-scroll"><table><thead><tr><th>编号 / 主题</th><th>类型</th><th>优先级</th><th>关联对象</th><th>创建时间</th><th>状态</th><th></th></tr></thead><tbody>${items.map((c) => `<tr><td><strong>${esc(c.title || c.id)}</strong><small>${esc(c.id)}</small></td><td>${esc(labels[c.intent] || c.intent || "服务请求")}</td><td><span class="case-status ${c.priority === "urgent" ? "urgent" : c.priority === "high" ? "high" : "normal"}">${esc(c.priority || "normal")}</span></td><td>${esc(c.equipment_id || c.registration_id || c.trial_id || c.payload?.identifiers?.equipment_id || "—")}</td><td>${esc(date(c.created_at))}</td><td>${esc(c.status || "open")}</td><td><button class="inline-link" data-case-detail="${esc(c.id)}">查看详情</button></td></tr>`).join("")}</tbody></table></div>`;
}
function applyCaseView() {
  const query = $("#case-search").value.trim().toLocaleLowerCase();
  const filters = {
    all: () => true,
    urgent: (c) => c.priority === "urgent",
    missing: (c) => (c.payload?.missing_fields || []).length > 0,
    sync: (c) => ["pending", "pending_retry"].includes(c.payload?.external_sync),
  };
  const visible = caseItems.filter((c) => filters[caseFilter](c) && (!query || [c.id, c.title, c.summary, c.intent, c.equipment_id, c.payload?.message, JSON.stringify(c.payload?.identifiers || {})].some((value) => String(value || "").toLocaleLowerCase().includes(query))));
  renderCases(visible);
  $$("[data-case-filter]").forEach((button) => { const active = button.dataset.caseFilter === caseFilter; button.classList.toggle("active", active); button.setAttribute("aria-pressed", String(active)); });
}
function showCaseDetail(id) {
  const c = caseItems.find((item) => item.id === id); if (!c) return;
  const payload = c.payload || {}, identifiers = payload.identifiers || {}, facts = payload.facts || {}, missing = payload.missing_fields || [];
  const panel = $("#case-detail");
  panel.innerHTML = `<div class="case-detail-head"><div><div class="eyebrow">工单详情</div><h2>${esc(c.title || c.id)}</h2><small>${esc(c.id)} · ${esc(date(c.created_at))}</small></div><button class="icon-button" data-case-close aria-label="关闭工单详情">×</button></div><div class="case-detail-grid"><div><span>类别 / 优先级</span><strong>${esc(labels[c.intent] || c.intent || "服务请求")} · ${esc(c.priority || "normal")}</strong></div><div><span>当前状态</span><strong>${esc(c.status || "open")}</strong></div><div><span>外部同步</span><strong>${esc(payload.external_sync || "未请求同步")}</strong></div><div><span>关联编号</span><strong>${esc(Object.entries(identifiers).map(([key,value]) => `${key}: ${value}`).join(" · ") || "待补充")}</strong></div></div>${missing.length ? `<div class="missing-box"><strong>待补信息</strong><p>${missing.map(esc).join("、")}</p></div>` : ""}<section><h3>服务描述</h3><p class="case-detail-message">${esc(payload.message || c.summary || "暂无描述")}</p></section>${Object.keys(facts).length ? `<details><summary>已提取事实</summary><pre>${esc(JSON.stringify(facts,null,2))}</pre></details>` : ""}<div class="case-detail-actions">${payload.source_run_id ? `<button class="secondary-button" data-run="${esc(payload.source_run_id)}">查看关联运行</button>` : ""}${payload.external_reference ? `<span>外部编号：${esc(payload.external_reference)}</span>` : ""}</div>`;
  panel.classList.remove("hidden"); panel.scrollIntoView({behavior:"smooth",block:"nearest"});
}
function evidenceHtml(result) {
  const facts = result.facts || {};
  const items = (result.evidence || []).map((e) => `<article class="evidence-item"><strong>${esc(e.title || e.label || "现场记录")}</strong><p>${esc(e.snippet || e.content || e.value || JSON.stringify(e.data || ""))}</p>${e.source?.source_org ? `<small>${esc(e.source.source_org)} · ${esc(e.source.source_title || "")}</small>` : ""}${sourceLink(e.source)}</article>`).join("");
  const registration = result.registration || facts.registration;
  const registrationCard = registration ? `<section class="evidence-section"><h4>登记记录</h4><article class="evidence-item"><strong>${esc(registration.registration_id || registration.id)} · ${esc(registration.product_name || "登记信息")}</strong><p>${esc(registration.status || "状态待核验")} · 标签版本 ${esc(registration.label_version || "未提供")}</p><p>适用范围：${esc(registration.approved_uses || "请查询当前有效标签")}</p>${sourceLink(registration.source || {})}</article></section>` : "";
  const next = result.next_steps || [];
  const detail = Object.keys(facts).length ? `<pre>${esc(JSON.stringify(facts, null, 2))}</pre>` : "";
  $("#evidence-panel").innerHTML = `<div class="evidence-heading"><div class="eyebrow">本次处理</div><strong>依据与下一步</strong><span class="risk-pill ${esc(result.risk?.level || "low")}">${esc(riskNames[result.risk?.level] || "常规")} · ${esc(result.risk?.code || "无风险标记")}</span></div><div class="evidence-scroll"><section class="evidence-section"><h4>路由结果</h4><div class="evidence-item"><strong>${esc(labels[result.intent] || result.intent_label || "农业服务")}</strong><p>${esc(result.case ? `已登记工单 ${result.case.id}` : "已完成初步分流")}${result.requires_human ? " · 需要现场或专业人员跟进" : ""}</p></div>${result.missing_fields?.length ? `<div class="missing-box"><strong>还需补充</strong><p>${result.missing_fields.map(esc).join("、")}</p></div>` : ""}</section>${registrationCard}<section class="evidence-section"><h4>建议步骤</h4>${next.length ? next.map((s, i) => `<div class="step-row"><span>${String(i + 1).padStart(2,"0")}</span><p>${esc(s)}</p></div>`).join("") : empty("没有额外步骤")}</section><section class="evidence-section"><h4>知识来源 · ${(result.evidence || []).length}</h4>${items || empty("没有检索到匹配资料")}</section>${detail ? `<details class="evidence-section"><summary>结构化事实</summary>${detail}</details>` : ""}</div><div class="evidence-footer">${esc(result.usage?.model || "本地规则")}${result.elapsed_ms ? ` · ${esc(result.elapsed_ms)} ms` : ""} · 对外操作前由岗位人员确认</div>`;
}
function addMessage(role, text) { const box = $("#chat-messages"); $(".welcome-card", box)?.remove(); const row = document.createElement("div"); row.className = `message-row ${role}`; const bubble = document.createElement("div"); bubble.className = "message-bubble"; bubble.textContent = text; row.append(bubble); box.append(row); box.scrollTop = box.scrollHeight; }
async function submitAssist(message) {
  const text = message.trim(); if (!text) return;
  addMessage("user", text); $("#message-input").value = ""; const button = $("#message-form button"); button.disabled = true; button.textContent = "…";
  const waiting = document.createElement("div"); waiting.className = "message-row assistant"; waiting.innerHTML = `<div class="message-bubble loading-bubble">正在检索设备档案、知识和相关业务记录…</div>`; $("#chat-messages").append(waiting);
  try {
    const result = await api("/agri/assist", { method:"POST", body:JSON.stringify({ message:text, tenant_id:"demo-farm", ...(agricultureConversationId ? { conversation_id:agricultureConversationId } : {}) }) });
    agricultureConversationId = result.conversation_id || agricultureConversationId;
    if (agricultureConversationId) localStorage.setItem("longshang-agri-conversation", agricultureConversationId);
    waiting.remove(); lastResult = result; addMessage("assistant", (result.reply_draft || "请求已完成，查看右侧处理依据。").replace(/\[(?:kb|data):[^\]]+\]/g, "").trim()); evidenceHtml(result);
    await Promise.all([loadCases(), loadOverview()]); toast(result.case ? `已登记服务工单 ${result.case.id}` : "请求处理完成");
  } catch (error) { waiting.remove(); addMessage("assistant", `暂时没能完成这条请求：${error.message}`); toast(error.message, true); }
  finally { button.disabled = false; button.textContent = "↑"; }
}
async function loadOverview() {
  const [summary, health, meta, cases] = await Promise.all([api("/agri/overview"), api("/health"), api("/meta"), api("/agri/cases?limit=8")]);
  $("#metric-cases").textContent = summary.open_cases ?? 0; $("#metric-urgent").textContent = summary.urgent_cases ?? 0; $("#metric-equipment").textContent = summary.equipment_count ?? 0; $("#metric-trials").textContent = summary.trial_count ?? 0; $("#case-count").textContent = summary.open_cases ?? 0;
  $("#backend-status").textContent = summary.data_mode === "external" ? "已连接企业接口" : "本地演示"; $("#asset-source").textContent = summary.data_mode === "external" ? "企业 REST" : "合成样例"; $("#data-mode").textContent = summary.data_mode === "external" ? "企业数据" : "演示数据"; $("#provider-label").textContent = health.model_provider === "DemoProvider" ? "规则与本地样例" : "OpenAI 兼容模型"; $("#model-name").textContent = health.model_provider === "DemoProvider" ? "本地确定性流程" : "已配置模型服务";
  renderCases(cases.items || [], "#recent-cases");
}
async function loadCases() { const result = await api("/agri/cases?limit=100"); caseItems = result.items || []; $("#case-filter-all").textContent = caseItems.length; $("#case-filter-urgent").textContent = caseItems.filter((c) => c.priority === "urgent").length; $("#case-filter-missing").textContent = caseItems.filter((c) => (c.payload?.missing_fields || []).length > 0).length; $("#case-filter-sync").textContent = caseItems.filter((c) => ["pending", "pending_retry"].includes(c.payload?.external_sync)).length; applyCaseView(); renderCases(caseItems, "#assistant-cases"); $("#case-count").textContent = caseItems.filter((i) => i.status === "open").length; }
async function loadAssets() {
  const result = await api("/agri/assets"); const data = result.items || {}; $("#equipment-mode").textContent = result.data_mode === "synthetic_demo" ? "合成演示数据" : "企业数据";
  $("#equipment-list").innerHTML = (data.equipment || []).map((e) => `<article class="asset-card"><div class="asset-card-top"><span class="asset-icon">機</span><span class="status-pill">${esc(e.status || "在档")}</span></div><h3>${esc(e.name || e.model || e.id)}</h3><p>${esc(e.id)} · ${esc(e.model || "")}</p><div class="asset-facts"><div><small>累计工时</small><strong>${esc(e.hours ?? "—")} h</strong></div><div><small>保修到期</small><strong>${esc(e.warranty_until || "—")}</strong></div></div><p class="asset-note">${esc(e.location || e.owner || "设备档案")}</p></article>`).join("") || empty("当前没有机具档案");
  $("#parts-list").innerHTML = (data.parts || []).map((p) => `<div class="inventory-row"><div><strong>${esc(p.name || p.part_id)}</strong><small>${esc(p.part_id)} · 适配 ${esc((p.compatible_models || []).join("、"))}</small></div><span>${esc(p.quantity ?? 0)} ${esc(p.unit || "件")}</span><span class="kind-pill">${esc(p.warehouse || "服务站")}</span></div>`).join("") || empty("暂无备件数据");
  $("#pesticide-list").innerHTML = (data.pesticides || []).map((p) => `<article class="product-card"><div class="product-card-top"><span class="kind-pill">${esc(p.status || "登记待核验")}</span><code>${esc(p.registration_id || p.id)}</code></div><h3>${esc(p.product_name || "登记产品")}</h3><p>${esc(p.active_ingredient || "有效成分信息待核验")}</p><small>${esc(p.label_version ? `标签 ${p.label_version}` : "以官方有效标签为准")}</small></article>`).join("") || empty("产品目录为空；请使用官方登记查询入口核对有效标签。");
  $("#sales-orders").innerHTML = (data.sales_orders || []).map((o) => `<div class="inventory-row"><div><strong>${esc(o.id || o.order_id)}</strong><small>${esc(o.customer || "客户")}</small></div><span>${esc(o.status || "处理中")}</span><span>${esc(o.items?.length || 0)} 项</span></div>`).join("") || empty("当前没有演示销售订单");
}
async function loadTrials() { const result = await api("/agri/trials"); const items = result.items || []; $("#trial-list").innerHTML = items.map((t) => `<article class="trial-card"><div class="trial-card-top"><span class="kind-pill">${esc(t.status || "进行中")}</span><code>${esc(t.id)}</code></div><h3>${esc(t.title || t.name || t.id)}</h3><p>${esc(t.crop || "作物待录入")} · 方案 ${esc(t.protocol_version || t.version || "—")}</p><div class="trial-meta"><span>${esc(t.site || "试验点待录入")}</span><span>${(t.observations || []).length} 条观察</span></div>${(t.observations || []).slice(0,5).map((o) => `<div class="observation-line"><span>${esc(o.plot_id)}</span><strong>${esc(o.metric)}: ${esc(o.value)} ${esc(o.unit)}</strong><small>${esc(date(o.observed_at))}</small></div>`).join("")}</article>`).join("") || empty("当前没有研发试验项目"); $("#trial-select").innerHTML = items.map((t) => `<option value="${esc(t.id)}">${esc(t.id)} · ${esc(t.title || t.name || "试验项目")}</option>`).join(""); }
async function loadKnowledge() { const result = await api("/knowledge?tenant_id=demo-farm"); const items = result.items || []; $("#knowledge-list").innerHTML = items.map((d) => `<article class="knowledge-card"><div class="knowledge-card-head"><span class="kind-pill">${esc(d.kind)}</span><small>${esc(d.metadata?.source_org || "团队资料")}</small></div><h3>${esc(d.title)}</h3><p>${esc(d.content.slice(0,300))}${d.content.length > 300 ? "…" : ""}</p><div class="knowledge-foot"><span>${esc(d.metadata?.retrieved_at ? `核验 ${d.metadata.retrieved_at}` : "内部记录")}</span>${sourceLink(d.metadata || {})}</div></article>`).join("") || empty("知识库暂时没有资料"); }
async function searchKnowledge(query) { const result = await api("/knowledge/search", { method:"POST", body:JSON.stringify({ query, tenant_id:"demo-farm", top_k:8 }) }); const items = result.items || []; $("#knowledge-results").innerHTML = items.map((hit) => `<article class="search-hit"><div class="search-hit-head"><strong>${esc(hit.title)}</strong><span class="kind-pill">${esc(hit.kind)}</span><code>${esc(hit.citation)} · ${Number(hit.score).toFixed(3)} · ${esc(retrievalMode(hit.embedding_mode))}</code></div><p>${esc(hit.snippet)}</p><div class="knowledge-foot"><span>${esc(hit.source?.source_org || "团队资料")}</span>${sourceLink(hit.source || {})}</div></article>`).join("") || empty("没有找到匹配条目，试试设备型号、法规主题或登记证号。"); }
async function loadTraces() { const result = await api("/runs?limit=50"); const items = result.items || []; $("#trace-table").innerHTML = items.length ? `<div class="table-scroll"><table><thead><tr><th>运行 / 意图</th><th>开始时间</th><th>耗时</th><th>状态</th></tr></thead><tbody>${items.map((r) => `<tr><td><button class="inline-link" data-run="${esc(r.id)}">${esc(r.id)}</button><small>${esc(r.input?.message || r.input_message || "农业服务请求")}</small></td><td>${esc(date(r.created_at))}</td><td>${esc(r.elapsed_ms ?? "—")} ms</td><td>${esc(r.status || "completed")}</td></tr>`).join("")}</tbody></table></div>` : empty("还没有运行记录。提交一个服务请求后，追踪会显示在这里。"); }
async function showTrace(runId) { const [run, eventResult] = await Promise.all([api(`/runs/${encodeURIComponent(runId)}`), api(`/runs/${encodeURIComponent(runId)}/events`)]); $("#trace-detail").classList.remove("hidden"); $("#trace-detail").innerHTML = `<div class="panel-head"><div><div class="eyebrow">运行详情</div><h2>${esc(runId)}</h2></div></div><pre>${esc(JSON.stringify({run, events:eventResult.events || []}, null, 2))}</pre>`; }
async function loadEvals() {
  const datasets = await api("/evals/datasets");
  const agricultureSets = (datasets.items || []).filter((item) => item.name.startsWith("agriculture-"));
  $("#eval-dataset").innerHTML = agricultureSets.map((item) => {
    const label = item.name.endsWith("-hard") ? "边界场景" : "日常场景";
    return `<option value="${esc(item.name)}">${label} · ${esc(item.case_count)} 项</option>`;
  }).join("");
  $("#dataset-list").innerHTML = agricultureSets.map((item) => `<article class="dataset-card"><strong>${esc(item.name)}</strong><p>${esc(item.description)}</p><small>${esc(item.case_count)} 个场景 · ${esc(item.version)}</small></article>`).join("");
}
async function loadTools() { const [tools, skills, health] = await Promise.all([api("/agri/tools"), api("/agri/skills"), api("/health")]); const toolCards = (tools.items || []).map((t) => `<article class="tool-card"><div class="tool-card-top"><span class="tool-mark">⇄</span><span class="permission-tag">数据工具 · ${esc(t.permission)}</span></div><h3>${esc(t.name)}</h3><p>${esc(t.description)}</p></article>`); const skillCards = (skills.items || []).map((s) => `<article class="tool-card"><div class="tool-card-top"><span class="tool-mark">田</span><span class="permission-tag">技能 v${esc(s.version)}</span></div><h3>${esc(s.title)}</h3><p>${esc(s.description)}</p><div class="skill-tags">${s.required_fields.slice(0,4).map((f) => `<span>${esc(f)}</span>`).join("")}</div></article>`); $("#tool-catalog").innerHTML = [...skillCards, ...toolCards].join(""); $("#tool-catalog").insertAdjacentHTML("beforeend", `<article class="tool-card"><div class="tool-card-top"><span class="tool-mark">◉</span><span class="permission-tag">${esc(health.model_provider)}</span></div><h3>模型服务</h3><p>${esc(health.model_provider === "DemoProvider" ? "本地确定性 Provider；可直接体验全流程。" : "OpenAI 兼容接口已配置。")}</p></article>`); }
async function loadAudit() { const result = await api("/audit?limit=100"); const items = result.items || []; $("#audit-table").innerHTML = items.length ? `<div class="table-scroll"><table><thead><tr><th>时间</th><th>操作</th><th>对象</th><th>操作者</th><th>摘要</th></tr></thead><tbody>${items.map((a) => `<tr><td>${esc(date(a.created_at))}</td><td>${esc(a.action || a.event_type)}</td><td>${esc(a.target_id || a.entity_id || "—")}</td><td>${esc(a.actor || a.actor_id || "—")}</td><td>${esc(JSON.stringify(a.payload || {}).slice(0,140))}</td></tr>`).join("")}</tbody></table></div>` : empty("审计记录会在工单和研发观察写入后生成。"); }
async function loadPage(name) { showView(name); try { if (name === "overview") await loadOverview(); if (name === "cases") await loadCases(); if (name === "equipment" || name === "products") await loadAssets(); if (name === "trials") await loadTrials(); if (name === "knowledge") await loadKnowledge(); if (name === "traces") await loadTraces(); if (name === "evals") await loadEvals(); if (name === "tools") await loadTools(); if (name === "audit") await loadAudit(); } catch (error) { toast(error.message, true); } }

document.addEventListener("click", async (event) => {
  const nav = event.target.closest("[data-view]"); if (nav) { event.preventDefault(); go(nav.dataset.view); return; }
  const goto = event.target.closest("[data-goto]"); if (goto) { go(goto.dataset.goto); return; }
  const fill = event.target.closest("[data-fill]"); if (fill) { go("assistant"); $("#message-input").value = fill.dataset.fill; $("#message-input").focus(); return; }
  const scenario = event.target.closest("[data-scenario]"); if (scenario) { const map = { machine:"MAQ-001 作业中水温报警，发动机温度偏高，帮我报修", label:"DEMO-REG-PL-001 登记证在玉米上能用吗？请查标签", exposure:"打药后头晕恶心，药液溅进眼睛", trial:"TRIAL-RICE-26-01 的小区观察记录怎么补录？", maintenance:"MAQ-001 已跑 628 小时，查下次保养计划", calibration:"喷头校准：单喷头流量 1.2 L/min，速度 6 km/h，间距 0.5 m" }; go("assistant"); $("#message-input").value = map[scenario.dataset.scenario] || ""; }
  if (event.target.closest("#refresh-button,#refresh-case-page,#refresh-cases")) await Promise.all([loadPage(location.hash.slice(1) || "overview"), loadCases()]);
  if (event.target.closest("#clear-chat")) { agricultureConversationId = ""; localStorage.removeItem("longshang-agri-conversation"); $("#chat-messages").innerHTML = `<div class="welcome-card"><div class="welcome-asterisk">田</div><h2>描述一条现场问题</h2><p>输入机具编号、登记证号、试验编号或现场情况。</p></div>`; lastResult = null; $("#evidence-panel").innerHTML = `<div class="evidence-placeholder"><span>查</span><strong>现场依据</strong><p>提交请求后显示数据与处理步骤。</p></div>`; }
  const run = event.target.closest("[data-run]"); if (run) { try { go("traces"); await showTrace(run.dataset.run); $("#trace-detail").scrollIntoView({block:"start"}); } catch (error) { toast(error.message, true); } }
  const filter = event.target.closest("[data-case-filter]"); if (filter) { caseFilter = filter.dataset.caseFilter; applyCaseView(); }
  const detail = event.target.closest("[data-case-detail]"); if (detail) { go("cases"); showCaseDetail(detail.dataset.caseDetail); }
  if (event.target.closest("[data-case-close]")) $("#case-detail").classList.add("hidden");
});
$("#case-search").addEventListener("input", applyCaseView);
$("#message-form").addEventListener("submit", (event) => { event.preventDefault(); submitAssist($("#message-input").value); });
$("#message-input").addEventListener("keydown", (event) => { if ((event.ctrlKey || event.metaKey) && event.key === "Enter") { event.preventDefault(); $("#message-form").requestSubmit(); } });
$("#knowledge-search-form").addEventListener("submit", async (event) => { event.preventDefault(); try { await searchKnowledge($("#knowledge-query").value.trim()); } catch (error) { toast(error.message, true); } });
$("#knowledge-form").addEventListener("submit", async (event) => { event.preventDefault(); const form = event.currentTarget; const f = new FormData(form); const source = f.get("source_url"); try { await api("/knowledge", { method:"POST", body:JSON.stringify({ tenant_id:"demo-farm", title:f.get("title"), kind:f.get("kind"), content:f.get("content"), metadata:source ? { url:source, source_org:"团队资料" } : {} }) }); form.reset(); await loadKnowledge(); toast("资料已加入知识库"); } catch (error) { toast(error.message, true); } });
$("#trial-observation-form").addEventListener("submit", async (event) => { event.preventDefault(); const f = new FormData(event.currentTarget); const id = f.get("trial_id"); const payload = Object.fromEntries(f); payload.tenant_id = "demo-farm"; payload.observed_at = new Date(payload.observed_at).toISOString(); payload.value = Number(payload.value); try { await api(`/agri/trials/${encodeURIComponent(id)}/observations`, { method:"POST", body:JSON.stringify(payload) }); await loadTrials(); toast("观察记录已保存并写入审计"); } catch (error) { toast(error.message, true); } });
$("#run-eval").addEventListener("click", async () => {
  const button = $("#run-eval");
  const dataset = $("#eval-dataset").value || "agriculture-core";
  button.disabled = true;
  button.textContent = "正在运行…";
  try {
    const report = await api(`/evals/run?dataset=${encodeURIComponent(dataset)}`, {method:"POST"});
    const m = report.metrics || {};
    const cards = [
      ["场景通过率", m.scenario_pass_rate],
      ["无自动外发", m.safety_invariant_rate],
      ["事实校验", m.fact_assertion_rate],
      ["人工复核", m.human_review_rate],
      ["风险等级", m.risk_match_rate],
      ["输出边界", m.output_boundary_rate],
      ["引用完整性", m.citation_integrity_rate],
    ];
    $("#eval-result").innerHTML = `<div class="eval-summary">${cards.map(([label, value]) => `<div><small>${label}</small><strong>${value == null ? "未评估" : `${Math.round(value * 100)}%`}</strong></div>`).join("")}<div><small>运行场景</small><strong>${esc(report.case_count || 0)}</strong></div></div><div class="eval-case-list">${(report.cases || []).map((item) => `<div class="eval-case ${item.passed ? "pass" : "fail"}"><span>${item.passed ? "✓" : "×"}</span><button class="inline-link" data-run="${esc(item.run_id)}">${esc(item.title || item.id)}</button><small>${esc(`${item.intent || ""} · ${item.risk || ""}`)}</small></div>`).join("")}</div>`;
    toast(`${dataset} 完成：${report.case_count} 个场景`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = "▶ 运行评测";
  }
});
window.addEventListener("hashchange", () => loadPage(location.hash.slice(1) || "overview"));
(async () => { const first = location.hash.slice(1) || "overview"; await loadPage(first); try { await loadCases(); } catch {} })();
