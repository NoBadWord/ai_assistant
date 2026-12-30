# -*- coding: utf-8 -*-
"""Проверка интерфейса после переработки:
  * все id, к которым обращается script.js, есть в index.html;
  * в index.html нет повторяющихся id;
  * в index.html нет ссылок на удалённые элементы старого интерфейса;
  * скобки в script.js и index.html сбалансированы;
  * в разметке остались только нужные термины («фрагменты», «документ-критерий»).
"""
import os
import re
import sys


PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HTML = os.path.join(PROJECT, "templates", "index.html")
JS = os.path.join(PROJECT, "static", "script.js")

FAILURES = []


def check(condition, message):
    print(("  OK   " if condition else "  FAIL ") + message)
    if not condition:
        FAILURES.append(message)


html = open(HTML, encoding="utf-8").read()
js = open(JS, encoding="utf-8").read()

print("== 1. Связка JS → HTML ==")
html_ids = re.findall(r'id="([^"]+)"', html)
used_ids = sorted(set(re.findall(r'el\("([^"]+)"\)', js)))
missing = [i for i in used_ids if i not in html_ids]
check(not missing, f"все {len(used_ids)} id из script.js есть в index.html"
      + (f"; нет: {missing}" if missing else ""))

print("\n== 2. Разметка ==")
duplicates = sorted({i for i in html_ids if html_ids.count(i) > 1})
check(not duplicates, f"повторяющихся id нет" + (f"; повторы: {duplicates}" if duplicates else ""))

removed = [old for old in ("uploadDocBtn", "panelCloud", "panelOllama", "useKnowledgeBase", "docScope")
           if old in html]
check(not removed, f"старые элементы удалены из разметки" + (f"; остались: {removed}" if removed else ""))

# Поле файла спрятано, а не удалено — оно нужно для выбора файла.
check('type="file"' in html and 'id="docFile"' in html, "скрытый input файла на месте")
check('class="dropzone"' in html, "drop-зона в разметке есть")
check('id="settingsModal"' in html, "модальное окно настроек есть")
check('id="settingsBtn"' in html, "кнопка-шестерёнка есть")
check('id="tooltip"' in html, "контейнер всплывающей подсказки есть")
check('data-tip=' in html, "подсказки «?» с tooltip есть")

print("\n== 3. Скобки ==")
for name, code in (("script.js", js), ("index.html", html)):
    for open_ch, close_ch in (("{", "}"), ("(", ")"), ("[", "]")):
        # Грубое сравнение количества — ловит случайно удалённый блок.
        check(code.count(open_ch) == code.count(close_ch),
              f"{name}: '{open_ch}{close_ch}' сбалансированы "
              f"({code.count(open_ch)}/{code.count(close_ch)})")

print("\n== 4. Терминология в интерфейсе ==")
for text, label in (("чанк", "«чанк»"), ("чанков", "«чанков»")):
    check(text not in html, f"в разметке нет {label}")
    check(text not in js, f"в скрипте нет {label}")
check("фрагмент" in html and "фрагмент" in js, "используется термин «фрагмент»")
check("документ-критери" in html or "Документы-критерии" in html,
      "используется термин «документ-критерий»")

print("\n== 5. Поведение кнопки проверки ==")
check('runCheckBtn.disabled' in js, "кнопка проверки управляется из скрипта")
check('id="runCheck"' in html and "disabled" in html, "кнопка проверки изначально неактивна")

print("\n== 6. Выбор источника модели в сайдбаре и в настройках ==")
check("до 20 МБ" not in html, "в подписи drop-зоны нет упоминания лимита размера")
check('id="providerSelect"' in html, "переключатель источника есть в сайдбаре")
check('id="providerSelectModal"' in html, "переключатель источника есть в настройках")
check("providerSelectModal" in js, "скрипт обращается к переключателю в настройках")
check("providerSelect.value = value" in js and "providerSelectModal.value = value" in js,
      "оба переключателя синхронизируются между собой")
check('providerSelect.addEventListener("change"' in js
      and 'providerSelectModal.addEventListener("change"' in js,
      "у обоих переключателей есть обработчик смены")

print("\n== 7. Пользовательские инструкции ==")
check('id="customInstructions"' in html, "поле инструкций есть в настройках")
check('id="resetInstructions"' in html, "кнопка очистки инструкций есть")
check('id="instructionsStatus"' in html, "статус инструкций выводится")
check("payload.instructions = customInstructions.value.trim()" in js,
      "инструкции отправляются вместе с запросом чата")
check("instructions: customInstructions.value.trim()" in js,
      "инструкции сохраняются в настройках браузера")
check("updateInstructionsUi" in js, "интерфейс инструкций обновляется из скрипта")
check("icon-btn--marked" in js and "icon-btn--marked" in open(os.path.join(PROJECT, "static", "style.css"), encoding="utf-8").read(),
      "шестерёнка помечается точкой при заданных инструкциях")

print()
if FAILURES:
    print(f"ПРОВАЛЕНО: {len(FAILURES)}")
    for item in FAILURES:
        print("  -", item)
    sys.exit(1)
print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
