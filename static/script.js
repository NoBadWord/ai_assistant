(() => {
  "use strict";

  const el = (id) => document.getElementById(id);

  const statusBox = el("status");
  const statusDot = el("statusDot");
  const statusText = el("statusText");

  const providerSelect = el("providerSelect");
  const providerSelectModal = el("providerSelectModal");

  const cloudApiKey = el("cloudApiKey");
  const cloudBaseUrl = el("cloudBaseUrl");
  const cloudModel = el("cloudModel");

  const ollamaHost = el("ollamaHost");
  const ollamaModel = el("ollamaModel");
  const ollamaModelRow = el("ollamaModelRow");
  const ollamaHint = el("ollamaHint");
  const refreshModels = el("refreshModels");

  // ---------- Настройки (модальное окно) ----------
  const settingsBtn = el("settingsBtn");
  const settingsModal = el("settingsModal");
  const settingsBackdrop = el("settingsBackdrop");
  const settingsClose = el("settingsClose");
  const settingsDone = el("settingsDone");
  const toggleApiKey = el("toggleApiKey");
  const customInstructions = el("customInstructions");
  const instructionsStatus = el("instructionsStatus");
  const resetInstructions = el("resetInstructions");
  const tooltip = el("tooltip");

  const chatLog = el("chatLog");
  const composer = el("composer");
  const messageInput = el("messageInput");
  const sendBtn = el("sendBtn");
  const convList = el("convList");
  const newChatBtn = el("newChatBtn");
  const convFilterBox = el("convFilter");
  const convListLabel = el("convListLabel");

  const embeddingProvider = el("embeddingProvider");
  const embeddingModel = el("embeddingModel");
  const retrievalTopK = el("retrievalTopK");
  const dropZone = el("dropZone");
  const chooseFileBtn = el("chooseFileBtn");
  const docFile = el("docFile");
  const uploadHint = el("uploadHint");
  const kbList = el("kbList");
  const kbStatus = el("kbStatus");
  const enableAllDocs = el("enableAllDocs");
  const disableAllDocs = el("disableAllDocs");
  const reindexDocs = el("reindexDocs");

  // ---------- Агентная проверка документов ----------
  const tabs = Array.from(document.querySelectorAll(".tab"));
  const panelChat = el("panelChat");
  const panelCheck = el("panelCheck");
  const checkTarget = el("checkTarget");
  const checkCriteria = el("checkCriteria");
  const checkInstruction = el("checkInstruction");
  const runCheckBtn = el("runCheck");
  const stopCheckBtn = el("stopCheck");
  const checkHint = el("checkHint");
  const checkProgress = el("checkProgress");
  const checkStatus = el("checkStatus");
  const checkRequirements = el("checkRequirements");
  const checkResult = el("checkResult");

  // ---------- Отчёт по документу ----------
  const panelReport = el("panelReport");
  const reportDocument = el("reportDocument");
  const reportInstruction = el("reportInstruction");
  const runReportBtn = el("runReport");
  const stopReportBtn = el("stopReport");
  const reportHint = el("reportHint");
  const reportProgress = el("reportProgress");
  const reportStatus = el("reportStatus");
  const reportOutline = el("reportOutline");
  const reportResult = el("reportResult");

  let currentProvider = "cloud";

  // id текущего диалога в БД. null означает "диалог ещё не создан" —
  // он появится после отправки первого сообщения.
  let currentConversationId = null;

  // Текущая активная потоковая генерация (если есть): AbortController для
  // локальной остановки чтения + request_id для остановки на сервере.
  let activeStream = null;

  // Текущая активная проверка документа — та же схема остановки.
  let activeCheck = null;

  // Текущий активный отчёт по документу — тоже своя схема остановки.
  let activeReport = null;

  // Активный режим работы: "chat" — обычный чат, "check" — проверка
  // документов, "report" — отчёт по документу. У режимов разные истории,
  // поэтому выбранный диалог запоминается отдельно для каждого из них.
  let activeTab = "chat";
  let selectedByMode = { chat: null, check: null, report: null };

  // Фильтр списка диалогов: "chat" | "check" | "report" | "all". По умолчанию
  // следует за активной вкладкой; ручной выбор "Все" сохраняется —
  // иначе можно было бы потерять доступ к диалогам.
  let convFilter = "chat";

  // ---------- Вспомогательные функции UI ----------

  function setStatus(kind, text) {
    statusBox.classList.remove("is-ok", "is-error");
    if (kind === "ok") statusBox.classList.add("is-ok");
    if (kind === "error") statusBox.classList.add("is-error");
    statusText.textContent = text;
  }

  function clearEmptyState() {
    const empty = chatLog.querySelector(".empty-state");
    if (empty) empty.remove();
  }

  function appendMessage(role, text, meta) {
    clearEmptyState();
    const div = document.createElement("div");
    div.className = `msg msg--${role}`;

    // Отчёт о проверке — структурированные данные: показываем его таблицей
    // соответствия, а не markdown-текстом.
    if (meta && meta.type === "compliance_report") {
      div.classList.add("msg--report");
      div.appendChild(renderComplianceReport(meta));
      chatLog.appendChild(div);
      chatLog.scrollTop = chatLog.scrollHeight;
      return div;
    }

    // Отметка о неудачной проверке — показываем как ошибку, а не как
    // обычный ответ модели.
    if (meta && meta.type === "check_status") {
      div.classList.add(meta.status === "error" ? "msg--error" : "msg--notice");
    }

    const textSpan = document.createElement("span");
    textSpan.className = "msg__text";
    textSpan.textContent = text;
    div.appendChild(textSpan);

    if (meta) {
      const metaEl = document.createElement("span");
      metaEl.className = "msg__meta";
      metaEl.textContent = meta;
      div.appendChild(metaEl);
    }
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
    return div;
  }

  function setMessageText(msgEl, text) {
    const span = msgEl.querySelector(".msg__text");
    if (span) span.textContent = text;
  }

  function setMessageMeta(msgEl, meta) {
    let span = msgEl.querySelector(".msg__meta");
    if (!span) {
      span = document.createElement("span");
      span.className = "msg__meta";
      msgEl.appendChild(span);
    }
    span.textContent = meta;
  }

  function setMessageSources(msgEl, sources) {
    if (!sources || sources.length === 0) return;
    let box = msgEl.querySelector(".msg__sources");
    if (!box) {
      box = document.createElement("div");
      box.className = "msg__sources";
      msgEl.insertBefore(box, msgEl.querySelector(".msg__meta"));
    }
    box.innerHTML = "";
    sources.forEach((s) => {
      // <details> — разворачиваемый блок без лишнего JS: свёрнут по
      // умолчанию, по клику показывает САМ найденный фрагмент — это и
      // позволяет сверить ответ модели с источником.
      const details = document.createElement("details");
      details.className = "msg__source";
      // Фрагмент второго яруса показан кратко (одной строкой) — помечаем
      // его, чтобы было видно, что это указатель на раздел, а не полный текст.
      if (s.tier === 2) details.classList.add("msg__source--brief");

      const summary = document.createElement("summary");
      const icon = s.match_type === "keyword" ? "🎯" : "📄";
      const pageLabel = s.page ? `, стр. ${s.page}` : "";
      summary.textContent = `${icon} ${s.filename}${pageLabel}`;
      summary.title = s.match_type === "keyword"
        ? "Найдено точным совпадением по кавычкам в вопросе"
        : "Найдено семантическим поиском";

      // Насколько близко фрагмент к вопросу. Для точных совпадений
      // расстояние не считается — там буквальное совпадение, а не
      // семантическая близость.
      const dist = document.createElement("span");
      dist.className = "msg__source-dist";
      if (s.match_type === "keyword") {
        dist.textContent = "точно";
        dist.title = "Найдено буквальным совпадением по термину в кавычках";
      } else if (typeof s.distance === "number") {
        dist.textContent = `d=${s.distance.toFixed(3)}`;
        dist.title = "Косинусная дистанция до вопроса: чем меньше, тем ближе";
      }
      if (dist.textContent) summary.appendChild(dist);

      if (s.tier === 2) {
        const brief = document.createElement("span");
        brief.className = "msg__source-tier";
        brief.textContent = "кратко";
        brief.title = "Фрагмент показан одной строкой: полный текст в контекст не попал";
        summary.appendChild(brief);
      }

      const body = document.createElement("div");
      body.className = "msg__source-snippet";
      body.textContent = s.snippet || "";

      details.appendChild(summary);
      details.appendChild(body);
      box.appendChild(details);
    });
  }

  // Предупреждение о поиске: если база знаний не сработала (например,
  // индекс построен другой моделью эмбеддингов), пользователь должен
  // видеть причину — иначе решит, что документов просто нет.
  function setMessageWarning(msgEl, text) {
    if (!text) return;
    let box = msgEl.querySelector(".msg__warning");
    if (!box) {
      box = document.createElement("div");
      box.className = "msg__warning";
      msgEl.insertBefore(box, msgEl.querySelector(".msg__meta"));
    }
    box.textContent = text;
  }

  // Поле растёт по высоте вместе с содержимым — и поле ввода в чате,
  // и поле уточнений к проверке или отчёту.
  function autoGrow(target, max) {
    const limit = max || 160;
    target.style.height = "auto";
    target.style.height = Math.min(target.scrollHeight, limit) + "px";
  }

  function autoResize() {
    autoGrow(messageInput, 160);
  }

  // ---------- Список диалогов (из БД) ----------

  function formatTime(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    return d.toLocaleString(undefined, { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
  }

  function renderConversationList(conversations) {
    convList.innerHTML = "";
    if (conversations.length === 0) {
      const empty = document.createElement("p");
      empty.className = "conv-list__empty";
      empty.textContent = convFilter === "check"
        ? "Пока нет сохранённых проверок."
        : (convFilter === "report"
          ? "Пока нет сохранённых отчётов."
          : (convFilter === "all"
            ? "Пока нет сохранённых диалогов."
            : "Пока нет сохранённых диалогов чата."));
      convList.appendChild(empty);
      return;
    }

    conversations.forEach((conv) => {
      const item = document.createElement("div");
      item.className = "conv-item" + (conv.id === currentConversationId ? " is-active" : "");

      const body = document.createElement("div");
      body.className = "conv-item__body";

      const title = document.createElement("div");
      title.className = "conv-item__title";
      title.textContent = conv.title;

      const meta = document.createElement("div");
      meta.className = "conv-item__meta";
      const badge = document.createElement("span");
      badge.className = `conv-item__badge conv-item__badge--${conv.type || "chat"}`;
      badge.textContent = conv.type === "check"
        ? "проверка"
        : (conv.type === "report" ? "отчёт" : "чат");
      meta.appendChild(badge);
      meta.appendChild(document.createTextNode(
        `${conv.message_count} сообщ. · ${formatTime(conv.updated_at)}`
      ));

      body.appendChild(title);
      body.appendChild(meta);

      const del = document.createElement("button");
      del.className = "conv-item__delete";
      del.type = "button";
      del.textContent = "✕";
      del.title = "Удалить";
      del.addEventListener("click", (event) => {
        event.stopPropagation();
        deleteConversation(conv.id);
      });

      item.appendChild(body);
      item.appendChild(del);
      item.addEventListener("click", () => selectConversation(conv.id));

      convList.appendChild(item);
    });
  }

  async function loadConversationList() {
    try {
      const params = new URLSearchParams();
      if (convFilter !== "all") params.set("type", convFilter);
      const res = await fetch(`/api/conversations?${params}`);
      const data = await res.json();
      if (data.ok) renderConversationList(data.conversations);
    } catch (err) {
      // Список диалогов не критичен для отправки нового сообщения —
      // ошибка сети и так видна в статусе сверху.
    }
  }

  // Выбранный диалог хранится отдельно для каждого режима: у чата, проверки
  // и отчёта свои истории, и переключение вкладки не должно путать их.
  function setActiveConversation(id) {
    currentConversationId = id;
    selectedByMode[activeTab] = id;
  }

  async function loadConversationMessages(id) {
    const res = await fetch(`/api/conversations/${id}/messages`);
    const data = await res.json();
    return data.ok ? data.messages : [];
  }

  // Обычный чат: сообщения выбранного диалога — в лог чата.
  async function renderChatConversation() {
    chatLog.innerHTML = "";
    const id = currentConversationId;
    if (id == null) {
      chatLog.innerHTML = '<div class="empty-state"><p>Диалог пуст. Отправьте первый запрос — или откройте «Проверка документа».</p></div>';
      return;
    }
    try {
      const messages = await loadConversationMessages(id);
      if (messages.length === 0) {
        clearEmptyState();
      }
      messages.forEach((m) => appendMessage(m.role, m.content, m.meta));
    } catch (err) {
      appendMessage("error", "Не удалось загрузить историю диалога.");
    }
  }

  // Режим проверки: результат выбранной проверки — в панель проверки.
  async function renderCheckConversation() {
    checkResult.innerHTML = "";
    checkRequirements.innerHTML = "";

    const id = currentConversationId;
    if (id == null) {
      checkHint.textContent = "";
      return;
    }

    let messages = [];
    try {
      messages = await loadConversationMessages(id);
    } catch (err) {
      checkHint.textContent = "Не удалось загрузить результаты проверки.";
      return;
    }

    const reportMsg = messages.slice().reverse().find(
      (m) => m.meta && m.meta.type === "compliance_report");
    const statusMsg = messages.slice().reverse().find(
      (m) => m.meta && m.meta.type === "check_status");

    if (reportMsg) {
      checkResult.appendChild(renderComplianceReport(reportMsg.meta));
      applyReportToForm(reportMsg.meta);
      checkHint.textContent = "";
    } else if (statusMsg) {
      const note = document.createElement("div");
      note.className = "check__note" +
        (statusMsg.meta.status === "error" ? " check__note--error" : "");
      note.textContent = statusMsg.content;
      checkResult.appendChild(note);
      checkHint.textContent = "";
    } else {
      checkHint.textContent = "У этой проверки пока нет результата.";
    }
  }

  // Подставляет в форму документы выбранной проверки — чтобы её можно
  // было сразу перепроверить с теми же настройками.
  function applyReportToForm(report) {
    if (!report) return;

    const target = report.target_document || {};
    if (target.id != null) {
      const option = checkTarget.querySelector(`option[value="${target.id}"]`);
      if (option) checkTarget.value = String(target.id);
    }

    const criteriaIds = new Set(
      (report.criteria_documents || []).map((doc) => String(doc.id))
    );
    checkCriteria.querySelectorAll('input[type="checkbox"]').forEach((input) => {
      input.checked = criteriaIds.has(input.value);
    });

    if (typeof report.instruction === "string") {
      checkInstruction.value = report.instruction;
      autoGrow(checkInstruction);
    }

    updateRunCheckState();
  }

  // ---------- Отчёт по документу ----------

  // Список документов в форме отчёта — тот же, что и в проверке, но выбирается
  // ровно один: отчёт разбирает конкретный документ.
  function renderReportDocuments(docs) {
    const previous = reportDocument.value;
    reportDocument.innerHTML = "";

    if (!docs || docs.length === 0) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "— нет загруженных документов —";
      reportDocument.appendChild(option);
      reportDocument.disabled = true;
      updateRunReportState();
      return;
    }

    reportDocument.disabled = false;
    docs.forEach((doc) => {
      const option = document.createElement("option");
      option.value = String(doc.id);
      option.textContent = doc.filename;
      reportDocument.appendChild(option);
    });
    if (previous && docs.some((doc) => String(doc.id) === previous)) {
      reportDocument.value = previous;
    }
    updateRunReportState();
  }

  function updateRunReportState() {
    const hasDoc = !!reportDocument.value && !reportDocument.disabled;
    runReportBtn.disabled = !hasDoc;
    runReportBtn.title = hasDoc
      ? "Построить отчёт по выбранному документу"
      : "Сначала выберите документ для разбора";
  }

  reportDocument.addEventListener("change", updateRunReportState);

  // Отчёт — структурированные данные, а не текст: показываем разбор
  // (карта разделов, тезисы с цитатами, нормативные пункты), а не markdown.
  function renderDocumentReport(report) {
    const wrap = document.createElement("div");
    wrap.className = "report report--doc";

    const summary = report.summary || {};

    const head = document.createElement("div");
    head.className = "report__head";
    const title = document.createElement("div");
    title.className = "report__title";
    title.textContent = "Отчёт по документу";
    const subtitle = document.createElement("div");
    subtitle.className = "report__subtitle";
    subtitle.textContent = `Документ: ${(report.document || {}).filename || "—"}`;
    head.appendChild(title);
    head.appendChild(subtitle);
    wrap.appendChild(head);

    const checked = (summary.checked_highlights || 0) + (summary.checked_items || 0);
    const verified = (summary.verified_highlights || 0) + (summary.verified_items || 0);
    const stats = document.createElement("div");
    stats.className = "report__stats";
    [
      { label: "разделов", value: summary.sections || 0, cls: "score" },
      { label: "без содержания", value: summary.empty_sections || 0, cls: "warn" },
      { label: "тезисов", value: summary.highlights || 0, cls: "ok" },
      { label: "пунктов", value: summary.items || 0, cls: "ok" },
      { label: "цитат подтверждено", value: `${verified} из ${checked}`, cls: verified === checked ? "ok" : "warn" },
    ].forEach((item) => {
      const box = document.createElement("div");
      box.className = `report__stat report__stat--${item.cls}`;
      const value = document.createElement("div");
      value.className = "report__stat-value";
      value.textContent = String(item.value);
      const label = document.createElement("div");
      label.className = "report__stat-label";
      label.textContent = item.label;
      box.appendChild(value);
      box.appendChild(label);
      stats.appendChild(box);
    });
    wrap.appendChild(stats);

    if (report.abstract) {
      const abstract = document.createElement("div");
      abstract.className = "report__abstract";
      const label = document.createElement("span");
      label.className = "report__abstract-label";
      label.textContent = "Резюме. ";
      abstract.appendChild(label);
      abstract.appendChild(document.createTextNode(report.abstract));
      wrap.appendChild(abstract);
    }

    const sectionsBox = document.createElement("div");
    sectionsBox.className = "report__sections";
    (report.sections || []).forEach((section) => {
      const sec = document.createElement("div");
      sec.className = "report__section" + (section.empty ? " report__section--empty" : "");

      const secHead = document.createElement("div");
      secHead.className = "report__section-head";
      const path = document.createElement("div");
      path.className = "report__section-path";
      path.textContent = section.path || "—";
      secHead.appendChild(path);
      const pages = section.pages || [];
      if (pages.length) {
        const pageLabel = document.createElement("span");
        pageLabel.className = "report__section-pages";
        pageLabel.textContent = "стр. " + pages.join(", ");
        secHead.appendChild(pageLabel);
      }
      sec.appendChild(secHead);

      const list = document.createElement("ul");
      list.className = "report__highlights";
      const highlights = section.highlights || [];
      if (!highlights.length) {
        const li = document.createElement("li");
        li.className = "report__empty-note";
        li.textContent = "содержания не найдено";
        list.appendChild(li);
      }
      highlights.forEach((highlight) => {
        list.appendChild(renderHighlightItem(highlight));
      });
      sec.appendChild(list);
      sectionsBox.appendChild(sec);
    });
    wrap.appendChild(sectionsBox);

    const items = report.items || [];
    if (items.length) {
      const box = document.createElement("div");
      box.className = "report__items";
      const boxTitle = document.createElement("div");
      boxTitle.className = "report__items-title";
      boxTitle.textContent = "Нормативные пункты";
      box.appendChild(boxTitle);
      const list = document.createElement("ul");
      list.className = "report__items-list";
      items.forEach((item) => list.appendChild(renderHighlightItem(item)));
      box.appendChild(list);
      wrap.appendChild(box);
    }

    return wrap;
  }

  // Один тезис или нормативный пункт: тезис, ссылка на страницу и точная
  // цитата с отметкой — подтверждена ли она текстом документа.
  function renderHighlightItem(item) {
    const li = document.createElement("li");
    li.className = "report__highlight";

    const text = document.createElement("div");
    text.className = "report__highlight-text";
    text.textContent = item.text || "";
    li.appendChild(text);

    const meta = document.createElement("div");
    meta.className = "report__highlight-meta";
    if (item.page) {
      const page = document.createElement("span");
      page.className = "report__page";
      page.textContent = `стр. ${item.page}`;
      meta.appendChild(page);
    }
    if (item.quote) {
      const quote = document.createElement("blockquote");
      quote.className = "report__quote" + (item.verified ? "" : " report__quote--unverified");
      quote.textContent = item.quote;
      meta.appendChild(quote);
      const mark = document.createElement("span");
      mark.className = "report__quote-mark";
      mark.textContent = item.verified ? "цитата подтверждена" : "цитата не найдена в тексте";
      mark.title = item.verified
        ? `Цитата найдена в документе${item.quote_where === "страница" ? " на указанной странице" : ""}`
        : "Цитата не совпала с текстом документа — возможно, модель пересказала её";
      meta.appendChild(mark);
    }
    li.appendChild(meta);
    return li;
  }

  // Режим отчёта: результат выбранного отчёта — в панель отчёта.
  async function renderReportConversation() {
    reportResult.innerHTML = "";
    reportOutline.innerHTML = "";

    const id = currentConversationId;
    if (id == null) {
      reportHint.textContent = "";
      return;
    }

    let messages = [];
    try {
      messages = await loadConversationMessages(id);
    } catch (err) {
      reportHint.textContent = "Не удалось загрузить отчёт.";
      return;
    }

    const reportMsg = messages.slice().reverse().find(
      (m) => m.meta && m.meta.type === "document_report");
    const statusMsg = messages.slice().reverse().find(
      (m) => m.meta && m.meta.type === "report_status");

    if (reportMsg) {
      reportResult.appendChild(renderDocumentReport(reportMsg.meta));
      applyDocumentReportToForm(reportMsg.meta);
      reportHint.textContent = "";
    } else if (statusMsg) {
      const note = document.createElement("div");
      note.className = "check__note" +
        (statusMsg.meta.status === "error" ? " check__note--error" : "");
      note.textContent = statusMsg.content;
      reportResult.appendChild(note);
      reportHint.textContent = "";
    } else {
      reportHint.textContent = "У этого отчёта пока нет результата.";
    }
  }

  function applyDocumentReportToForm(report) {
    if (!report) return;
    const document_ = report.document || {};
    if (document_.id != null) {
      const option = reportDocument.querySelector(`option[value="${document_.id}"]`);
      if (option) reportDocument.value = String(document_.id);
    }
    if (typeof report.instruction === "string") {
      reportInstruction.value = report.instruction;
      autoGrow(reportInstruction);
    }
    updateRunReportState();
  }

  function setReportStatus(text) {
    reportStatus.textContent = text || "";
  }

  function toggleReportUI(isRunning) {
    runReportBtn.hidden = isRunning;
    stopReportBtn.hidden = !isRunning;
    if (isRunning) {
      runReportBtn.disabled = true;
    } else {
      updateRunReportState();
    }
  }

  async function stopReport() {
    if (!activeReport) return;
    const { controller, requestId } = activeReport;
    controller.abort();
    try {
      await fetch("/api/chat/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: requestId }),
      });
    } catch (err) {
      // Локальное чтение уже остановлено через AbortController.
    }
  }

  stopReportBtn.addEventListener("click", stopReport);

  runReportBtn.addEventListener("click", async () => {
    if (activeReport) return;

    const documentId = reportDocument.value;
    if (!documentId) {
      reportHint.textContent = "Выберите документ для разбора.";
      return;
    }
    reportHint.textContent = "";

    const payload = {
      provider: currentProvider,
      model: currentProvider === "cloud" ? cloudModel.value.trim() : ollamaModel.value,
      api_key: cloudApiKey.value.trim(),
      base_url: cloudBaseUrl.value.trim(),
      host: ollamaHost.value.trim(),
      document_id: Number(documentId),
      instruction: reportInstruction.value.trim(),
    };

    const requestId = (crypto.randomUUID && crypto.randomUUID()) ||
      `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    payload.request_id = requestId;

    const controller = new AbortController();
    activeReport = { controller, requestId };
    toggleReportUI(true);

    reportProgress.hidden = false;
    setReportStatus("Строю отчёт…");
    reportOutline.innerHTML = "";
    reportResult.innerHTML = "";

    // Живой отчёт: карта разделов появляется сразу, тезисы — по мере
    // разбора разделов.
    let liveReport = null;

    const renderLive = () => {
      reportResult.innerHTML = "";
      if (liveReport) reportResult.appendChild(renderDocumentReport(liveReport));
    };

    try {
      const res = await fetch("/api/report/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        throw new Error(`Сервер вернул ошибку ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sep;
        while ((sep = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          if (!rawEvent.startsWith("data:")) continue;

          let data;
          try {
            data = JSON.parse(rawEvent.slice(5).trim());
          } catch (err) {
            continue;
          }

          if (data.type === "start") {
            if (data.conversation_id != null) setActiveConversation(data.conversation_id);
            setReportStatus("Строю карту разделов…");
          } else if (data.type === "stage") {
            setReportStatus(data.message);
          } else if (data.type === "outline") {
            liveReport = {
              type: "document_report",
              document: { filename: data.document || "" },
              abstract: "",
              sections: [],
              items: [],
              summary: { sections: (data.sections || []).length },
            };
            reportOutline.innerHTML = "";
            (data.sections || []).forEach((section) => {
              const chip = document.createElement("span");
              chip.className = "report__chip";
              chip.textContent = section.path;
              chip.title = section.pages && section.pages.length
                ? "стр. " + section.pages.join(", ")
                : "";
              reportOutline.appendChild(chip);
            });
            renderLive();
          } else if (data.type === "section") {
            if (!liveReport) continue;
            liveReport.sections.push(data.section || {});
            liveReport.summary.sections = liveReport.sections.length;
            liveReport.summary.highlights = liveReport.sections.reduce(
              (acc, s) => acc + ((s.highlights || []).length), 0);
            liveReport.summary.empty_sections = liveReport.sections.filter(
              (s) => !(s.highlights || []).length).length;
            renderLive();
          } else if (data.type === "items") {
            if (!liveReport) continue;
            liveReport.items = (data.items || []).map((item) => ({
              id: item.id, text: item.text, page: item.page, quote: "",
            }));
            liveReport.summary.items = liveReport.items.length;
            renderLive();
            setReportStatus(`Найдено нормативных пунктов: ${data.count || 0}.`);
          } else if (data.type === "abstract") {
            if (!liveReport) continue;
            liveReport.abstract = data.text || "";
            renderLive();
          } else if (data.type === "done") {
            reportResult.innerHTML = "";
            reportResult.appendChild(renderDocumentReport(data.report));
            setReportStatus(
              `Отчёт готов за ${data.elapsed_sec} с. Отчёт сохранён в истории отчётов.`
            );
            reportOutline.innerHTML = "";
            applyDocumentReportToForm(data.report);
            loadConversationList();
          } else if (data.type === "stopped") {
            setReportStatus("Отчёт остановлен пользователем.");
            loadConversationList();
          } else if (data.type === "error") {
            setReportStatus("");
            reportHint.textContent = data.error || "Неизвестная ошибка построения отчёта.";
            await renderReportConversation();
            loadConversationList();
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        setReportStatus("Отчёт остановлен пользователем.");
      } else {
        setReportStatus("");
        reportHint.textContent = "Ошибка сети при построении отчёта.";
      }
    } finally {
      activeReport = null;
      toggleReportUI(false);
    }
  });

  // Содержимое активной панели для текущего выбранного диалога.
  async function renderModeContent() {
    // Список документов нужен и сайдбару, и формам проверки и отчёта —
    // грузим его первым, чтобы подставить документы в формы.
    await loadDocuments();
    if (activeTab === "chat") {
      await renderChatConversation();
    } else if (activeTab === "check") {
      await renderCheckConversation();
    } else {
      await renderReportConversation();
    }
  }

  async function selectConversation(id) {
    if (activeStream) await stopGeneration();
    if (activeCheck) await stopCheck();
    if (activeReport) await stopReport();
    setActiveConversation(id);
    await renderModeContent();
    loadConversationList();
  }

  function startNewChat() {
    if (activeStream) stopGeneration();
    if (activeCheck) stopCheck();
    if (activeReport) stopReport();
    setActiveConversation(null);
    if (activeTab === "chat") {
      chatLog.innerHTML = '<div class="empty-state"><p>Диалог пуст. Отправьте первый запрос — или откройте «Проверка документа».</p></div>';
    } else if (activeTab === "check") {
      checkResult.innerHTML = "";
      checkRequirements.innerHTML = "";
      checkStatus.textContent = "";
      checkHint.textContent = "";
    } else {
      reportResult.innerHTML = "";
      reportOutline.innerHTML = "";
      reportStatus.textContent = "";
      reportHint.textContent = "";
    }
    loadConversationList();
    loadDocuments();
  }

  async function deleteConversation(id) {
    try {
      await fetch(`/api/conversations/${id}`, { method: "DELETE" });
    } catch (err) {
      // игнорируем — список всё равно перезагрузится ниже
    }
    if (id === currentConversationId) {
      startNewChat();
    } else {
      loadConversationList();
    }
  }

  newChatBtn.addEventListener("click", startNewChat);

  // Фильтр списка диалогов: чат / проверки / отчёты / все.
  function applyConvFilterButtons() {
    convFilterBox.querySelectorAll(".conv-filter__btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.filter === convFilter);
    });
  }

  convFilterBox.querySelectorAll(".conv-filter__btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      convFilter = btn.dataset.filter;
      applyConvFilterButtons();
      loadConversationList();
    });
  });

  // ---------- Переключение способа подключения модели ----------

  // Поля, зависящие от провайдера, живут в модальном окне «Настройки»,
  // а в сайдбаре остался только сам переключатель. Переключатель есть
  // в обоих местах, и они связаны.
  function setProvider(value) {
    currentProvider = value;
    providerSelect.value = value;
    providerSelectModal.value = value;

    const isCloud = currentProvider === "cloud";
    cloudModel.hidden = !isCloud;
    ollamaModelRow.hidden = isCloud;
    ollamaHint.hidden = isCloud;
    if (!isCloud && ollamaModel.options.length === 0) {
      loadOllamaModels();
    }
    saveSettings();
  }

  providerSelect.addEventListener("change", () => setProvider(providerSelect.value));
  providerSelectModal.addEventListener("change", () => setProvider(providerSelectModal.value));

  // ---------- Настройки: модальное окно ----------

  // В localStorage хранятся только несекретные параметры. API-ключ не
  // сохраняется — он живёт только в памяти вкладки и уходит с ней.
  const SETTINGS_KEY = "ai-assistant:settings";

  function loadSavedSettings() {
    try {
      const raw = localStorage.getItem(SETTINGS_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (saved.provider) providerSelect.value = saved.provider;
      if (saved.cloud_model) cloudModel.value = saved.cloud_model;
      if (saved.ollama_host) ollamaHost.value = saved.ollama_host;
      if (saved.embedding_provider) embeddingProvider.value = saved.embedding_provider;
      if (saved.embedding_model) embeddingModel.value = saved.embedding_model;
      if (saved.top_k) retrievalTopK.value = saved.top_k;
      if (saved.instructions) customInstructions.value = saved.instructions;
    } catch (err) {
      // Повреждённые настройки — просто начинаем с умолчаний.
    }
  }

  function saveSettings() {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify({
        provider: providerSelect.value,
        cloud_model: cloudModel.value.trim(),
        ollama_host: ollamaHost.value.trim(),
        embedding_provider: embeddingProvider.value,
        embedding_model: embeddingModel.value.trim(),
        top_k: retrievalTopK.value,
        instructions: customInstructions.value.trim(),
      }));
    } catch (err) {
      // localStorage может быть недоступен — интерфейс от этого не ломается.
    }
  }

  function openSettings() {
    settingsModal.hidden = false;
    document.body.classList.add("is-modal-open");
    updateInstructionsUi();
    settingsDone.focus();
  }

  function closeSettings() {
    settingsModal.hidden = true;
    document.body.classList.remove("is-modal-open");
    settingsBtn.focus();
  }

  settingsBtn.addEventListener("click", openSettings);
  settingsClose.addEventListener("click", closeSettings);
  settingsDone.addEventListener("click", () => {
    saveSettings();
    closeSettings();
  });
  settingsBackdrop.addEventListener("click", closeSettings);

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !settingsModal.hidden) {
      closeSettings();
      return;
    }
    // Фокус не должен уходить из модального окна, пока оно открыто.
    if (event.key === "Tab" && !settingsModal.hidden) {
      const focusable = settingsModal.querySelectorAll(
        "button, input, select, textarea, summary, [tabindex]:not([tabindex='-1'])"
      );
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
  });

  // Показать / скрыть API-ключ.
  toggleApiKey.addEventListener("click", () => {
    const shown = cloudApiKey.type === "text";
    cloudApiKey.type = shown ? "password" : "text";
    toggleApiKey.setAttribute("aria-pressed", shown ? "false" : "true");
    toggleApiKey.textContent = shown ? "👁" : "🙈";
    toggleApiKey.title = shown ? "Показать ключ" : "Скрыть ключ";
  });

  // ---------- Пользовательские инструкции ----------

  // Инструкции — это правила поведения модели, которые пользователь пишет
  // сам: они уезжают вместе с запросом и становятся системным промптом.
  function updateInstructionsUi() {
    const text = customInstructions.value.trim();
    if (text) {
      const lines = text.split("\n").length;
      instructionsStatus.textContent =
        `Инструкции заданы: ${lines} ${lines === 1 ? "строка" : "строк"}, ${text.length} символов`;
    } else {
      instructionsStatus.textContent = "Инструкции не заданы";
    }
    // Точка на шестерёнке — видно, что инструкции заданы, не открывая настройки.
    settingsBtn.classList.toggle("icon-btn--marked", !!text);
    autoGrow(customInstructions, 220);
  }

  customInstructions.addEventListener("input", () => {
    updateInstructionsUi();
    saveSettings();
  });

  resetInstructions.addEventListener("click", () => {
    customInstructions.value = "";
    updateInstructionsUi();
    saveSettings();
  });

  // ---------- Подсказки «?» ----------

  function showTooltip(target) {
    const text = target.getAttribute("data-tip");
    if (!text) return;
    tooltip.textContent = text;
    tooltip.hidden = false;
    const rect = target.getBoundingClientRect();
    const tipRect = tooltip.getBoundingClientRect();
    let left = rect.left + rect.width / 2 - tipRect.width / 2;
    left = Math.max(8, Math.min(left, window.innerWidth - tipRect.width - 8));
    let top = rect.bottom + 8;
    if (top + tipRect.height > window.innerHeight - 8) {
      top = Math.max(8, rect.top - tipRect.height - 8);
    }
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  }

  function hideTooltip() {
    tooltip.hidden = true;
  }

  function tipTarget(event) {
    const node = event.target;
    return node && node.closest ? node.closest("[data-tip]") : null;
  }

  document.addEventListener("mouseover", (event) => {
    const tip = tipTarget(event);
    if (tip) showTooltip(tip);
    else hideTooltip();
  });
  document.addEventListener("focusin", (event) => {
    const tip = tipTarget(event);
    if (tip) showTooltip(tip);
    else hideTooltip();
  });
  document.addEventListener("focusout", hideTooltip);
  window.addEventListener("scroll", hideTooltip, true);

  // ---------- Ollama: загрузка списка моделей ----------

  async function loadOllamaModels() {
    ollamaHint.textContent = "Загрузка списка моделей…";
    ollamaModel.innerHTML = "";
    try {
      const params = new URLSearchParams({ host: ollamaHost.value });
      const res = await fetch(`/api/ollama/models?${params}`);
      const data = await res.json();

      if (!data.ok) {
        ollamaHint.textContent = data.error || "Не удалось получить список моделей.";
        return;
      }
      if (data.models.length === 0) {
        ollamaHint.textContent = "На сервере Ollama не найдено ни одной модели. " +
          "Установите модель командой: ollama pull <имя>";
        return;
      }

      data.models.forEach((name) => {
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        ollamaModel.appendChild(opt);
      });
      ollamaHint.textContent = `Найдено моделей: ${data.models.length}`;
    } catch (err) {
      ollamaHint.textContent = "Ошибка сети при обращении к Ollama.";
    }
  }

  refreshModels.addEventListener("click", loadOllamaModels);
  ollamaHost.addEventListener("change", loadOllamaModels);

  // ---------- База знаний (документы для RAG) ----------

  embeddingProvider.addEventListener("change", () => {
    embeddingModel.value = embeddingProvider.value === "ollama"
      ? embeddingModel.dataset.defaultOllama
      : embeddingModel.dataset.defaultCloud;
    saveSettings();
  });

  function renderDocuments(docs) {
    kbList.innerHTML = "";
    const enabledCount = docs.filter((doc) => doc.enabled).length;

    if (docs.length === 0) {
      const empty = document.createElement("p");
      empty.className = "kb-list__empty";
      empty.textContent = "В базе знаний пока нет документов.";
      kbList.appendChild(empty);
      kbStatus.textContent = "";
      return;
    }

    // Сводка: сколько документов участвует в поиске.
    kbStatus.textContent = enabledCount === 0
      ? "Ни один документ не включён — поиск по базе знаний не выполняется."
      : `Включено ${enabledCount} из ${docs.length}. По включённым документам модель ищет фрагменты для ответа.`;

    docs.forEach((doc) => {
      const item = document.createElement("div");
      item.className = "kb-item" + (doc.enabled ? "" : " kb-item--off");

      // Галочка включения документа: включённые документы участвуют
      // в поиске по базе знаний, выключенные — нет.
      const toggle = document.createElement("input");
      toggle.type = "checkbox";
      toggle.className = "kb-item__toggle";
      toggle.checked = !!doc.enabled;
      toggle.title = doc.enabled
        ? "Документ участвует в поиске. Снимите галочку, чтобы исключить его."
        : "Документ выключен — в поиск не попадает.";
      toggle.addEventListener("change", async () => {
        toggle.disabled = true;
        try {
          const res = await fetch(`/api/documents/${doc.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ enabled: toggle.checked }),
          });
          const data = await res.json();
          if (!data.ok) {
            toggle.checked = !toggle.checked;
            uploadHint.textContent = data.error || "Не удалось изменить состояние документа.";
          }
        } catch (err) {
          toggle.checked = !toggle.checked;
          uploadHint.textContent = "Не удалось изменить состояние документа.";
        } finally {
          toggle.disabled = false;
          loadDocuments();
        }
      });

      const body = document.createElement("div");
      body.className = "kb-item__body";

      const title = document.createElement("div");
      title.className = "kb-item__title";
      title.textContent = doc.filename;

      const meta = document.createElement("div");
      meta.className = "kb-item__meta";
      meta.textContent = `${doc.chunk_count} фрагментов`;

      body.appendChild(title);
      body.appendChild(meta);

      const del = document.createElement("button");
      del.className = "kb-item__delete";
      del.type = "button";
      del.textContent = "✕";
      del.title = "Удалить документ";
      del.addEventListener("click", () => deleteDocument(doc.id));

      item.appendChild(toggle);
      item.appendChild(body);
      item.appendChild(del);
      kbList.appendChild(item);
    });
  }

  async function setAllDocumentsEnabled(enabled) {
    try {
      const res = await fetch("/api/documents", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled }),
      });
      const data = await res.json();
      if (!data.ok) {
        uploadHint.textContent = data.error || "Не удалось изменить состояние документов.";
      }
    } catch (err) {
      uploadHint.textContent = "Не удалось изменить состояние документов.";
    }
    loadDocuments();
  }

  enableAllDocs.addEventListener("click", () => setAllDocumentsEnabled(true));
  disableAllDocs.addEventListener("click", () => setAllDocumentsEnabled(false));

  // Пересборка индекса базы знаний текущей моделью эмбеддингов. Нужна,
  // когда модель сменилась: векторы разных моделей имеют разную
  // размерность и в одном индексе не смешиваются.
  reindexDocs.addEventListener("click", async () => {
    reindexDocs.disabled = true;
    const previous = reindexDocs.textContent;
    reindexDocs.textContent = "Переиндексация…";
    kbStatus.textContent = "Пересобираю индекс базы знаний…";
    let message = "";
    try {
      const payload = {
        embedding_provider: embeddingProvider.value,
        embedding_model: embeddingModel.value.trim(),
      };
      if (embeddingProvider.value === "cloud") {
        payload.api_key = cloudApiKey.value.trim();
        payload.base_url = cloudBaseUrl.value.trim();
      } else {
        payload.host = ollamaHost.value.trim();
      }

      const res = await fetch("/api/documents/reindex", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (data.ok) {
        const done = (data.results || []).filter((item) => item.status === "ok").length;
        message = `Индекс пересобран: документов ${done}, фрагментов ${data.chunk_count}.`;
      } else {
        message = `Переиндексация не удалась: ${data.error || "неизвестная причина"}`;
      }
    } catch (err) {
      message = "Не удалось переиндексировать базу знаний.";
    } finally {
      reindexDocs.disabled = false;
      reindexDocs.textContent = previous;
      await loadDocuments();
      // Сообщение ставим ПОСЛЕ обновления списка: loadDocuments() пишет в ту
      // же строку статуса и затёр бы его.
      if (message) kbStatus.textContent = message;
    }
  });

  async function loadDocuments() {
    try {
      const res = await fetch("/api/documents");
      const data = await res.json();
      if (data.ok) {
        renderDocuments(data.documents);
        renderCheckDocuments(data.documents);
        renderReportDocuments(data.documents);
      }
    } catch (err) {
      // необязательный виджет — молча пропускаем сетевую ошибку
    }
  }

  async function deleteDocument(id) {
    try {
      await fetch(`/api/documents/${id}`, { method: "DELETE" });
    } finally {
      loadDocuments();
    }
  }

  // ---------- Загрузка документа: drop-зона ----------

  const ALLOWED_EXTENSIONS = [".txt", ".md", ".pdf", ".docx"];
  const MAX_FILE_SIZE = 20 * 1024 * 1024;

  function fileExtension(name) {
    const dot = (name || "").lastIndexOf(".");
    return dot === -1 ? "" : name.slice(dot).toLowerCase();
  }

  // Проверка формата и размера ДО отправки: чтобы пользователь сразу
  // получил понятный ответ, а не серверную ошибку через полминуты.
  function validateFile(file) {
    const ext = fileExtension(file.name);
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      return `Формат «${ext || "без расширения"}» не поддерживается. ` +
        `Допустимы: ${ALLOWED_EXTENSIONS.join(", ")}.`;
    }
    if (file.size === 0) {
      return "Файл пустой — индексировать нечего.";
    }
    if (file.size > MAX_FILE_SIZE) {
      const size = (file.size / (1024 * 1024)).toFixed(1);
      return `Файл слишком большой (${size} МБ). Максимум — 20 МБ.`;
    }
    return null;
  }

  function setUploadStatus(text, kind) {
    uploadHint.textContent = text || "";
    uploadHint.classList.toggle("is-error", kind === "error");
    uploadHint.classList.toggle("is-ok", kind === "ok");
  }

  async function uploadFile(file) {
    const problem = validateFile(file);
    if (problem) {
      setUploadStatus(problem, "error");
      return;
    }

    setUploadStatus(`Индексирую «${file.name}»…`);
    const formData = new FormData();
    formData.append("file", file);
    formData.append("embedding_provider", embeddingProvider.value);
    formData.append("embedding_model", embeddingModel.value.trim());
    if (embeddingProvider.value === "cloud") {
      formData.append("api_key", cloudApiKey.value.trim());
      formData.append("base_url", cloudBaseUrl.value.trim());
    } else {
      formData.append("host", ollamaHost.value.trim());
    }

    try {
      const res = await fetch("/api/documents", { method: "POST", body: formData });
      const data = await res.json();
      if (data.ok) {
        setUploadStatus(
          `Готово: «${file.name}» — ${data.chunk_count} фрагментов в базе знаний.`,
          "ok"
        );
        docFile.value = "";
        loadDocuments();
      } else {
        setUploadStatus(data.error || "Не удалось загрузить документ.", "error");
      }
    } catch (err) {
      setUploadStatus("Ошибка сети при загрузке документа.", "error");
    }
  }

  dropZone.addEventListener("click", () => docFile.click());
  chooseFileBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    docFile.click();
  });
  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      docFile.click();
    }
  });

  docFile.addEventListener("change", () => {
    const file = docFile.files[0];
    if (file) uploadFile(file);
  });

  ["dragenter", "dragover"].forEach((type) => {
    dropZone.addEventListener(type, (event) => {
      event.preventDefault();
      event.stopPropagation();
      dropZone.classList.add("is-over");
    });
  });
  ["dragleave", "dragend"].forEach((type) => {
    dropZone.addEventListener(type, () => dropZone.classList.remove("is-over"));
  });
  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    dropZone.classList.remove("is-over");
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) uploadFile(file);
  });

  // Браузер не должен открывать перетащенный файл вместо загрузки.
  ["dragover", "drop"].forEach((type) => {
    window.addEventListener(type, (event) => {
      if (!dropZone.contains(event.target)) event.preventDefault();
    });
  });

  // ---------- Проверка состояния приложения ----------

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("bad status");
      await res.json();
      setStatus("ok", "сервер запущен");
    } catch (err) {
      setStatus("error", "сервер недоступен");
    }
  }

  // ---------- Отправка сообщения (потоковая генерация) ----------

  function toggleSendingUI(isStreaming) {
    messageInput.disabled = isStreaming;
    sendBtn.classList.toggle("btn--stop", isStreaming);
    sendBtn.textContent = isStreaming ? "Остановить" : "Отправить";
  }

  async function stopGeneration() {
    if (!activeStream) return;
    const { controller, requestId } = activeStream;
    controller.abort();
    try {
      await fetch("/api/chat/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: requestId }),
      });
    } catch (err) {
      // Локальное чтение уже остановлено через AbortController — если
      // запрос на сервер не дошёл, генерация сама упрётся в разрыв.
    }
  }

  async function sendMessageStreaming(payload) {
    const requestId = (crypto.randomUUID && crypto.randomUUID()) ||
      `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    payload.request_id = requestId;

    const controller = new AbortController();
    activeStream = { controller, requestId };
    toggleSendingUI(true);

    const assistantEl = appendMessage("assistant", "");
    let accumulated = "";
    let sawTerminalEvent = false;

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        throw new Error(`Сервер вернул ошибку ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sep;
        while ((sep = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          if (!rawEvent.startsWith("data:")) continue;

          let data;
          try {
            data = JSON.parse(rawEvent.slice(5).trim());
          } catch (err) {
            continue;
          }

          if (data.type === "start") {
            if (data.conversation_id != null) setActiveConversation(data.conversation_id);
            if (data.sources && data.sources.length > 0) {
              setMessageSources(assistantEl, data.sources);
            }
            if (data.search_warning) {
              setMessageWarning(assistantEl, data.search_warning);
            }
          } else if (data.type === "chunk") {
            accumulated += data.text;
            setMessageText(assistantEl, accumulated);
            chatLog.scrollTop = chatLog.scrollHeight;
          } else if (data.type === "done" || data.type === "stopped") {
            sawTerminalEvent = true;
            const suffix = data.type === "stopped" ? " · остановлено пользователем" : "";
            setMessageMeta(
              assistantEl,
              `${payload.provider} · ${payload.model} · ${data.elapsed_sec} с · ` +
              `контекст: ${data.context_size} сообщ.${suffix}`
            );
          } else if (data.type === "error") {
            sawTerminalEvent = true;
            if (accumulated) {
              setMessageMeta(assistantEl, "ответ прерван из-за ошибки — см. ниже");
              appendMessage("error", data.error || "Неизвестная ошибка генерации.");
            } else {
              // Пузырь ответа НЕ удаляем: в нём может быть предупреждение
              // о поиске по базе знаний (например, индекс построен другой
              // моделью эмбеддингов). Пользователь обязан видеть причину.
              assistantEl.classList.add("msg--error");
              setMessageText(assistantEl, data.error || "Неизвестная ошибка генерации.");
              setMessageMeta(assistantEl, "ошибка генерации");
            }
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        if (!sawTerminalEvent) {
          setMessageMeta(assistantEl, accumulated ? "остановлено пользователем" : "запрос отменён");
          if (!accumulated) assistantEl.remove();
        }
      } else if (!accumulated) {
        assistantEl.remove();
        appendMessage("error", "Ошибка сети при обращении к серверу приложения.");
      } else {
        setMessageMeta(assistantEl, "соединение прервано");
      }
    } finally {
      activeStream = null;
      toggleSendingUI(false);
      loadConversationList();
    }
  }

  composer.addEventListener("submit", (event) => {
    event.preventDefault();

    // Пока идёт генерация, кнопка формы работает как "Остановить" —
    // повторный клик по ней не отправляет новое сообщение.
    if (activeStream) {
      stopGeneration();
      return;
    }

    const message = messageInput.value.trim();
    if (!message) return;

    const payload = { provider: currentProvider, message, conversation_id: currentConversationId };
    // Поля обоих провайдеров передаются всегда: чат использует нужный ему
    // набор, а эмбеддинги могут идти через другого провайдера.
    payload.model = currentProvider === "cloud" ? cloudModel.value.trim() : ollamaModel.value;
    payload.api_key = cloudApiKey.value.trim();
    payload.base_url = cloudBaseUrl.value.trim();
    payload.host = ollamaHost.value.trim();

    // Настройки базы знаний передаются всегда: сама база включается
    // автоматически, если есть хотя бы один включённый документ.
    payload.embedding_provider = embeddingProvider.value;
    payload.embedding_model = embeddingModel.value.trim();
    // Пользовательские инструкции на сервере становятся системным промптом.
    payload.instructions = customInstructions.value.trim();
    const topK = parseInt(retrievalTopK.value, 10);
    if (!isNaN(topK) && topK > 0) {
      payload.retrieval_top_k = topK;
    }

    appendMessage("user", message);
    messageInput.value = "";
    autoResize();

    sendMessageStreaming(payload);
  });

  messageInput.addEventListener("input", autoResize);
  messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });

  // ---------- Вкладки «Чат» / «Проверка документа» / «Отчёт по документу» ----------

  function switchTab(name) {
    if (activeTab === name) return;
    if (activeStream) stopGeneration();
    if (activeCheck) stopCheck();
    if (activeReport) stopReport();

    activeTab = name;
    tabs.forEach((tab) => tab.classList.toggle("is-active", tab.dataset.tab === name));
    panelChat.hidden = name !== "chat";
    panelCheck.hidden = name !== "check";
    panelReport.hidden = name !== "report";

    // Возвращаем диалог, который был выбран в этом режиме до переключения.
    currentConversationId = selectedByMode[name];

    // Список диалогов следует за вкладкой — но ручной выбор "Все"
    // сохраняем, чтобы ничего не спрятать от пользователя.
    if (convFilter !== "all") {
      convFilter = name;
      applyConvFilterButtons();
    }

    convListLabel.textContent = name === "chat"
      ? "Диалоги"
      : (name === "check" ? "Проверки" : "Отчёты");
    newChatBtn.title = name === "chat"
      ? "Новый диалог"
      : (name === "check" ? "Новая проверка" : "Новый отчёт");

    renderModeContent();
    loadConversationList();
  }

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
  });

  // ---------- Агентная проверка документов ----------

  const STATUS_CLASS = {
    complies: "ok",
    partial: "warn",
    fails: "bad",
    pending: "pending",
  };

  // Отчёт о проверке — таблица соответствия. Один и тот же рендер
  // используется и для живого результата, и для истории диалога.
  function renderComplianceReport(report) {
    const wrap = document.createElement("div");
    wrap.className = "report";

    const summary = report.summary || {};
    const criteriaNames = (report.criteria_documents || [])
      .map((doc) => doc.filename)
      .join(", ");

    const head = document.createElement("div");
    head.className = "report__head";

    const title = document.createElement("div");
    title.className = "report__title";
    title.textContent = "Отчёт о проверке документа";

    const subtitle = document.createElement("div");
    subtitle.className = "report__subtitle";
    subtitle.textContent =
      `Проверяемый документ: ${(report.target_document || {}).filename || "—"}` +
      (criteriaNames ? ` · Критерии: ${criteriaNames}` : "");

    head.appendChild(title);
    head.appendChild(subtitle);
    wrap.appendChild(head);

    const stats = document.createElement("div");
    stats.className = "report__stats";
    const statItems = [
      { label: "соответствует", value: summary.complies || 0, cls: "ok" },
      { label: "частично", value: summary.partial || 0, cls: "warn" },
      { label: "не соответствует", value: summary.fails || 0, cls: "bad" },
    ];
    if (typeof report.score === "number") {
      statItems.push({ label: "из 100", value: report.score, cls: "score" });
    }
    statItems.forEach((item) => {
      const box = document.createElement("div");
      box.className = `report__stat report__stat--${item.cls}`;
      const value = document.createElement("div");
      value.className = "report__stat-value";
      value.textContent = String(item.value);
      const label = document.createElement("div");
      label.className = "report__stat-label";
      label.textContent = item.label;
      box.appendChild(value);
      box.appendChild(label);
      stats.appendChild(box);
    });
    wrap.appendChild(stats);

    const table = document.createElement("table");
    table.className = "report__table";

    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    ["№", "Требование", "Результат", "Комментарий и необходимые действия"].forEach((text) => {
      const th = document.createElement("th");
      th.textContent = text;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    (report.requirements || []).forEach((item, index) => {
      const tr = document.createElement("tr");

      const num = document.createElement("td");
      num.className = "report__num";
      num.textContent = String(index + 1);
      tr.appendChild(num);

      const requirement = document.createElement("td");
      const requirementText = document.createElement("div");
      requirementText.className = "report__req-text";
      requirementText.textContent = item.requirement || item.title || "";
      requirement.appendChild(requirementText);
      if (item.source_file) {
        const source = document.createElement("div");
        source.className = "report__req-source";
        source.textContent =
          "источник: " + item.source_file +
          (item.source_page ? `, стр. ${item.source_page}` : "");
        requirement.appendChild(source);
      }
      tr.appendChild(requirement);

      const statusCell = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = `report__badge report__badge--${STATUS_CLASS[item.status] || "pending"}`;
      badge.textContent = item.status_label || "проверяется…";
      statusCell.appendChild(badge);
      tr.appendChild(statusCell);

      const commentCell = document.createElement("td");
      const comment = document.createElement("div");
      comment.textContent = item.comment || "";
      commentCell.appendChild(comment);
      if (item.evidence) {
        const evidence = document.createElement("div");
        evidence.className = "report__evidence";
        evidence.textContent = "найдено: " + item.evidence;
        commentCell.appendChild(evidence);
      }
      tr.appendChild(commentCell);

      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);

    if (report.conclusion) {
      const conclusion = document.createElement("div");
      conclusion.className = "report__conclusion";
      const label = document.createElement("span");
      label.className = "report__conclusion-label";
      label.textContent = "Заключение: ";
      conclusion.appendChild(label);
      conclusion.appendChild(document.createTextNode(report.conclusion));
      wrap.appendChild(conclusion);
    }

    if (report.priority_actions && report.priority_actions.length > 0) {
      const actions = document.createElement("div");
      actions.className = "report__actions";
      const label = document.createElement("div");
      label.className = "report__conclusion-label";
      label.textContent = "Что нужно сделать в первую очередь:";
      actions.appendChild(label);
      const list = document.createElement("ul");
      report.priority_actions.forEach((action) => {
        const li = document.createElement("li");
        li.textContent = action;
        list.appendChild(li);
      });
      actions.appendChild(list);
      wrap.appendChild(actions);
    }

    return wrap;
  }

  // ---------- Выбор документов для проверки ----------

  // Кнопка «Запустить проверку» активна только когда выбран проверяемый
  // документ и хотя бы один документ-критерий — иначе запуск провалится.
  function updateRunCheckState() {
    const targetId = checkTarget.value;
    const hasTarget = !!targetId && !checkTarget.disabled;
    const checked = Array.from(checkCriteria.querySelectorAll("input:checked"));
    const hasCriteria = checked.some((input) => input.value !== targetId);
    // Отмечен только сам проверяемый документ — это не критерий, поэтому
    // объясняем причину блокировки.
    const onlyTargetChecked = checked.length > 0 && !hasCriteria;

    runCheckBtn.disabled = !(hasTarget && hasCriteria);
    if (hasTarget && hasCriteria) {
      runCheckBtn.title = "Проверить документ по выбранным критериям";
    } else if (!hasTarget) {
      runCheckBtn.title = "Сначала выберите документ на проверку";
    } else if (onlyTargetChecked) {
      runCheckBtn.title =
        "Проверяемый документ не может быть и критерием — отметьте другой документ";
    } else {
      runCheckBtn.title = "Отметьте хотя бы один документ-критерий";
    }
  }

  function renderCheckDocuments(docs) {
    const previousTarget = checkTarget.value;
    const previousChecked = new Set(
      Array.from(checkCriteria.querySelectorAll("input:checked")).map((input) => input.value)
    );

    checkTarget.innerHTML = "";
    checkCriteria.innerHTML = "";

    if (!docs || docs.length === 0) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "— нет загруженных документов —";
      checkTarget.appendChild(option);
      checkTarget.disabled = true;

      const empty = document.createElement("p");
      empty.className = "kb-list__empty";
      empty.textContent =
        "Сначала загрузите документы в базу знаний (слева): проверяемый документ и критерии.";
      checkCriteria.appendChild(empty);
      updateRunCheckState();
      return;
    }

    checkTarget.disabled = false;
    docs.forEach((doc) => {
      const option = document.createElement("option");
      option.value = String(doc.id);
      option.textContent = doc.filename;
      checkTarget.appendChild(option);
    });
    if (previousTarget && docs.some((doc) => String(doc.id) === previousTarget)) {
      checkTarget.value = previousTarget;
    }

    docs.forEach((doc) => {
      const label = document.createElement("label");
      label.className = "check__criteria-item";

      const input = document.createElement("input");
      input.type = "checkbox";
      input.value = String(doc.id);
      input.checked = previousChecked.has(String(doc.id));

      const name = document.createElement("span");
      name.className = "check__criteria-name";
      name.textContent = doc.filename;

      label.appendChild(input);
      label.appendChild(name);
      checkCriteria.appendChild(label);
    });

    updateRunCheckState();
  }

  // Проверяемый документ не может быть одновременно и критерием —
  // снимаем галочку, чтобы пользователю не пришлось думать об этом.
  checkTarget.addEventListener("change", () => {
    const input = checkCriteria.querySelector(`input[value="${checkTarget.value}"]`);
    if (input) input.checked = false;
    updateRunCheckState();
  });

  // Отметка критерия тоже влияет на готовность кнопки.
  checkCriteria.addEventListener("change", updateRunCheckState);

  // «Уточнения к проверке» растёт по высоте вместе с текстом.
  checkInstruction.addEventListener("input", () => autoGrow(checkInstruction, 160));

  // ---------- Запуск проверки ----------

  function toggleCheckUI(isRunning) {
    runCheckBtn.hidden = isRunning;
    stopCheckBtn.hidden = !isRunning;
    if (isRunning) {
      runCheckBtn.disabled = true;
    } else {
      updateRunCheckState();
    }
  }

  function setCheckStatus(text) {
    checkStatus.textContent = text || "";
  }

  async function stopCheck() {
    if (!activeCheck) return;
    const { controller, requestId } = activeCheck;
    controller.abort();
    try {
      await fetch("/api/chat/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request_id: requestId }),
      });
    } catch (err) {
      // Локальное чтение уже остановлено через AbortController.
    }
  }

  stopCheckBtn.addEventListener("click", stopCheck);

  runCheckBtn.addEventListener("click", async () => {
    if (activeCheck) return;

    const targetId = checkTarget.value;
    const checkedIds = Array.from(checkCriteria.querySelectorAll("input:checked"))
      .map((input) => input.value);
    const criteriaIds = checkedIds.filter((id) => id !== targetId);

    if (!targetId) {
      checkHint.textContent = "Выберите документ, который нужно проверить.";
      return;
    }
    if (checkedIds.length === 0) {
      checkHint.textContent = "Отметьте хотя бы один документ-критерий.";
      return;
    }
    if (criteriaIds.length === 0) {
      checkHint.textContent =
        "Документ-критерий должен отличаться от проверяемого — отметьте другой документ.";
      return;
    }
    checkHint.textContent = "";

    const payload = {
      provider: currentProvider,
      model: currentProvider === "cloud" ? cloudModel.value.trim() : ollamaModel.value,
      api_key: cloudApiKey.value.trim(),
      base_url: cloudBaseUrl.value.trim(),
      host: ollamaHost.value.trim(),
      embedding_provider: embeddingProvider.value,
      embedding_model: embeddingModel.value.trim(),
      target_document_id: Number(targetId),
      criteria_document_ids: criteriaIds.map(Number),
      instruction: checkInstruction.value.trim(),
      // conversation_id не передаём: каждая проверка — отдельный диалог
      // типа 'check'.
    };

    const requestId = (crypto.randomUUID && crypto.randomUUID()) ||
      `${Date.now()}-${Math.random().toString(16).slice(2)}`;
    payload.request_id = requestId;

    const controller = new AbortController();
    activeCheck = { controller, requestId };
    toggleCheckUI(true);

    checkProgress.hidden = false;
    setCheckStatus("Запуск проверки…");
    checkRequirements.innerHTML = "";
    checkResult.innerHTML = "";

    // Живой отчёт: по мере вынесения вердиктов по требованиям таблица
    // заполняется, а в конце заменяется финальным отчётом агента.
    let liveReport = null;

    const renderLive = () => {
      checkResult.innerHTML = "";
      if (liveReport) checkResult.appendChild(renderComplianceReport(liveReport));
    };

    try {
      const res = await fetch("/api/check/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        throw new Error(`Сервер вернул ошибку ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sep;
        while ((sep = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          if (!rawEvent.startsWith("data:")) continue;

          let data;
          try {
            data = JSON.parse(rawEvent.slice(5).trim());
          } catch (err) {
            continue;
          }

          if (data.type === "start") {
            if (data.conversation_id != null) setActiveConversation(data.conversation_id);
            setCheckStatus("Готовлю документы…");
          } else if (data.type === "stage") {
            setCheckStatus(data.message);
          } else if (data.type === "requirements") {
            setCheckStatus(`Найдено требований: ${data.count}. Проверяю…`);
            checkRequirements.innerHTML = "";
            (data.requirements || []).forEach((item) => {
              const chip = document.createElement("span");
              chip.className = "check__req-chip";
              chip.textContent = item.title || item.id;
              checkRequirements.appendChild(chip);
            });

            liveReport = {
              type: "compliance_report",
              target_document: { filename: data.target_document || "" },
              criteria_documents: [],
              summary: { complies: 0, partial: 0, fails: 0, total: data.count },
              requirements: (data.requirements || []).map((item) => ({
                id: item.id,
                title: item.title,
                requirement: item.title,
                status: null,
                status_label: "",
              })),
            };
            renderLive();
          } else if (data.type === "verdict") {
            const item = data.requirement || {};
            if (liveReport) {
              const existing = liveReport.requirements.find((r) => r.id === item.id);
              if (existing) {
                Object.assign(existing, item);
              } else {
                liveReport.requirements.push(item);
              }
              liveReport.summary.total = liveReport.requirements.length;
              liveReport.summary.complies =
                liveReport.requirements.filter((r) => r.status === "complies").length;
              liveReport.summary.partial =
                liveReport.requirements.filter((r) => r.status === "partial").length;
              liveReport.summary.fails =
                liveReport.requirements.filter((r) => r.status === "fails").length;
            }
            renderLive();
            setCheckStatus(`Проверено требований: ${liveReport ? liveReport.requirements.filter((r) => r.status).length : 0}`);
          } else if (data.type === "done") {
            const report = data.report;
            checkResult.innerHTML = "";
            checkResult.appendChild(renderComplianceReport(report));
            setCheckStatus(
              `Проверка завершена за ${data.elapsed_sec} с. Отчёт сохранён в истории проверок.`
            );
            checkRequirements.innerHTML = "";
            // Отчёт остаётся в диалоге проверки — в чат он не попадает,
            // у режимов разные истории.
            applyReportToForm(report);
            loadConversationList();
          } else if (data.type === "stopped") {
            setCheckStatus("Проверка остановлена пользователем.");
            loadConversationList();
          } else if (data.type === "error") {
            setCheckStatus("");
            checkHint.textContent = data.error || "Неизвестная ошибка проверки.";
            // Причина сбоя сохранена в диалоге проверки — подгружаем её,
            // чтобы не потерять.
            await renderCheckConversation();
            loadConversationList();
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        setCheckStatus("Проверка остановлена пользователем.");
      } else {
        setCheckStatus("");
        checkHint.textContent = "Ошибка сети при запуске проверки.";
      }
    } finally {
      activeCheck = null;
      toggleCheckUI(false);
    }
  });

  // ---------- Инициализация ----------

  loadSavedSettings();
  setProvider(providerSelect.value);
  updateInstructionsUi();
  checkHealth();
  applyConvFilterButtons();
  loadConversationList();
  loadDocuments();
  updateRunCheckState();
  updateRunReportState();
})();
