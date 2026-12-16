const names = {
  bm25: 'BM25', dense: 'Векторный поиск', hybrid: 'Гибридный поиск',
  multi: 'По частям вопроса', table: 'По тексту и таблицам',
  qwen: 'Qwen3 4B без RAG', gemma: 'Gemma 3 4B без RAG',
};
const profiles = { legacy: 'Исходный корпус', expanded: 'Расширенный корпус', current: 'Текущая версия' };
const percent = new Intl.NumberFormat('ru', { style: 'percent', maximumFractionDigits: 1 });
const decimal = new Intl.NumberFormat('ru', { maximumFractionDigits: 3 });
const asPercent = value => value ? percent.format(Number(value)) : '—';
const asDecimal = value => value ? decimal.format(Number(value)) : '—';
const columns = {
  models: [
    ['system', 'Конфигурация'], ['n', 'Вопросов'], ['criteria_score', 'Пункты эталона', asPercent],
    ['full_count', 'Полных ответов'], ['unsupported_rate', 'Существенные ошибки ↓', asPercent],
    ['citation_recall', 'Покрытие ссылок', asPercent],
  ],
  retrieval: [
    ['system', 'Поиск', value => names[value]], ['profile', 'Версия', value => profiles[value]],
    ['core_recall', 'Исходные · Recall@5', asPercent], ['core_mrr', 'Исходные · MRR@5', asDecimal],
    ['practical_recall', 'Практика · Recall@5', asPercent], ['practical_mrr', 'Практика · MRR@5', asDecimal],
  ],
  historical: [
    ['system', 'Система', value => names[value]], ['facts_fact_score', 'Факты', asPercent],
    ['search_fact_score', 'Ответ об источнике', asPercent],
    ['hallucinations_unsupported_rate', 'Галлюцинации ↓', asPercent],
    ['tables_numeric_exact', 'Таблицы', asPercent], ['synthesis_fact_score', 'Синтез', asPercent],
  ],
};

function populate(section, data) {
  const target = document.querySelector('#quality-' + section);
  const table = document.createElement('table');
  const head = table.createTHead().insertRow();
  for (const [, label] of columns[section]) {
    const cell = document.createElement('th');
    cell.scope = 'col';
    cell.textContent = label;
    head.append(cell);
  }
  const body = table.createTBody();
  for (const row of data) {
    const line = body.insertRow();
    for (const [key, , format] of columns[section]) {
      const value = row[key];
      line.insertCell().textContent = (format ? format(value) : value) ?? '—';
    }
  }
  target.querySelector('.metrics-table').replaceChildren(table);
  target.hidden = false;
}

const status = document.querySelector('#quality-status');
fetch('/api/quality').then(response => {
  if (!response.ok) throw new Error('Отчёт недоступен');
  return response.json();
}).then(tables => {
  for (const section of Object.keys(columns)) populate(section, tables[section]);
  status.hidden = true;
}).catch(() => {
  status.textContent = 'Не удалось загрузить результаты. Обновите страницу или откройте методику в репозитории.';
});
