const form = document.querySelector('#question-form');
const question = document.querySelector('#question');
const model = document.querySelector('#model');
const method = document.querySelector('#method');
const submit = document.querySelector('#submit');
const modelNote = document.querySelector('#model-note');
const reply = document.querySelector('#reply');
const result = document.querySelector('#result');
const answerText = document.querySelector('#answer-text');
const answerMeta = document.querySelector('#answer-meta');
const sourceSection = document.querySelector('#source-section');
const sources = document.querySelector('#sources');
const copy = document.querySelector('#copy');
const empty = document.querySelector('#empty');
const loading = document.querySelector('#loading');
const error = document.querySelector('#error');
const announcement = document.querySelector('#announcement');
let lastAnswer = '';

function showError(message) {
  empty.hidden = true;
  error.textContent = message;
  error.hidden = false;
}

function addOptions(select, entries) {
  select.replaceChildren(...entries.map(entry => {
    const option = new Option(entry.label, entry.id);
    option.disabled = entry.available === false;
    if (option.disabled) option.textContent += ' · не подключена';
    return option;
  }));
  select.disabled = false;
}

function updateModeNote() {
  modelNote.hidden = model.value !== 'search';
  const hasModel = [...model.options].some(option => option.value !== 'search' && !option.disabled);
  modelNote.textContent = hasModel ? 'В этом режиме доступны страницы источников и расчёты по таблицам.' :
    'Для связных ответов подключите GPT или Ollama на сервере. Поиск и расчёты уже доступны.';
}

async function loadConfig() {
  try {
    const response = await fetch('/api/config');
    if (!response.ok) throw new Error();
    const config = await response.json();
    addOptions(model, config.models);
    addOptions(method, config.methods);
    model.value = config.models.find(entry => entry.available).id;
    method.value = 'table';
    const corpus = document.querySelector('#corpus');
    corpus.textContent = config.corpus.demo
      ? `Демонстрационная подборка · Источников: ${config.corpus.sources}`
      : `Страниц PDF: ${config.corpus.pages} · Источников: ${config.corpus.sources}`;
    corpus.hidden = false;
    submit.disabled = false;
    updateModeNote();
  } catch {
    showError('Не удалось загрузить настройки. Проверьте, запущен ли сервер, и обновите страницу.');
  }
}

function element(tag, className, text) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (text !== undefined) item.textContent = text;
  return item;
}

function renderAnswer(text, citations) {
  answerText.replaceChildren(...text.split(/\n\s*\n/).map(line => {
    const paragraph = element('p');
    for (const part of line.split(/(\[\d+\]|\*\*[^*\n]+\*\*)/g)) {
      const number = Number(part.slice(1, -1));
      if (part.startsWith('[') && citations.has(number)) {
        const link = element('a', 'reference', part);
        link.href = `#source-${number}`;
        link.setAttribute('aria-label', `К источнику ${number}`);
        link.addEventListener('click', () => {
          document.getElementById(`source-${number}`).open = true;
        });
        paragraph.append(link);
      } else if (part.startsWith('**') && part.endsWith('**')) {
        paragraph.append(element('strong', '', part.slice(2, -2)));
      } else {
        paragraph.append(part);
      }
    }
    return paragraph;
  }));
}

function renderSources(pages) {
  sources.replaceChildren(...pages.map(page => {
    const card = element('details', 'source');
    card.id = `source-${page.number}`;
    card.toggleAttribute('cited', page.cited);
    const heading = element('summary');
    const caption = element('span', 'source-caption');
    caption.append(element('strong', '', page.locator), element('span', '', page.title));
    heading.append(element('span', 'source-number', `[${page.number}]`), caption);
    const link = element('a', '', 'Открыть источник');
    const arrow = element('span', 'link-arrow', '→');
    arrow.setAttribute('aria-hidden', 'true');
    link.append(arrow);
    link.href = page.url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    card.append(heading, element('p', '', page.excerpt), link);
    return card;
  }));
  sourceSection.hidden = !pages.length;
}

function setLoading(active) {
  loading.hidden = !active;
  submit.disabled = active;
  model.disabled = active;
  method.disabled = active;
  result.setAttribute('aria-busy', String(active));
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (submit.disabled) return;
  const value = question.value.trim();
  if (!value) {
    question.setCustomValidity('Введите вопрос.');
    question.reportValidity();
    return;
  }
  const payload = { question: value, model: model.value, method: method.value };
  const modelLabel = model.selectedOptions[0].textContent;
  const methodLabel = method.selectedOptions[0].textContent;
  empty.hidden = reply.hidden = error.hidden = copy.hidden = true;
  copy.textContent = 'Копировать';
  announcement.textContent = 'Ищу по источникам…';
  setLoading(true);
  try {
    const response = await fetch('/api/answer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === 'string' ? data.detail : 'Проверьте вопрос и выбранные настройки.');
    }
    lastAnswer = data.answer;
    renderAnswer(data.answer, new Set(data.sources.map(page => page.number)));
    renderSources(data.sources);
    answerMeta.textContent = data.mode === 'calculation' ? 'Расчёт по таблице' :
      data.mode === 'recommendation' ? 'Подбор снасти по справочникам' :
      data.mode === 'generated' ? `${modelLabel} · ${methodLabel}` : methodLabel;
    reply.hidden = false;
    copy.hidden = !navigator.clipboard || data.mode === 'search';
    announcement.textContent = 'Ответ готов.';
  } catch (failure) {
    showError(failure instanceof TypeError || failure instanceof SyntaxError
      ? 'Не удалось получить ответ от сервера. Попробуйте ещё раз.' : failure.message);
    announcement.textContent = '';
  } finally {
    setLoading(false);
    if (matchMedia('(max-width: 640px)').matches) result.scrollIntoView({ block: 'start' });
  }
});

question.addEventListener('input', () => question.setCustomValidity(''));
question.addEventListener('keydown', event => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
    event.preventDefault();
    if (!submit.disabled) form.requestSubmit();
  }
});

for (const example of document.querySelectorAll('.example')) {
  example.addEventListener('click', () => {
    question.value = example.dataset.question;
    question.setCustomValidity('');
    question.focus();
  });
}

model.addEventListener('change', updateModeNote);
copy.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(lastAnswer);
    copy.textContent = 'Скопировано';
    announcement.textContent = 'Ответ скопирован.';
  } catch {
    announcement.textContent = 'Не удалось скопировать автоматически.';
    copy.textContent = 'Не скопировано';
  }
});

const shortcut = document.querySelector('#shortcut');
if (/Mac/i.test(navigator.userAgent)) shortcut.querySelector('kbd').textContent = '⌘';
shortcut.hidden = false;
loadConfig();
