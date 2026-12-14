const state = { sessionId: null, messages: [] };
const thread = document.querySelector('#thread');
const welcome = document.querySelector('#welcome');
const messageInput = document.querySelector('#message');
const sendButton = document.querySelector('#send');
const sessionList = document.querySelector('#conversation-list');
const title = document.querySelector('#conversation-title');
const healthStatus = document.querySelector('#health-status');
const messageTemplate = document.querySelector('#message-template');

async function request(path, options = {}) {
  const response = await fetch(path, { headers: { 'Content-Type': 'application/json', ...(options.headers || {}) }, ...options });
  if (!response.ok) {
    let detail = 'Request failed.';
    try { detail = (await response.json()).detail || detail; } catch { /* Keep fallback. */ }
    throw new Error(detail);
  }
  return response.json();
}

function resetConversation() {
  state.sessionId = null; state.messages = []; title.textContent = 'New conversation'; renderMessages();
  document.querySelectorAll('.conversation-list button').forEach((button) => button.classList.remove('active'));
  messageInput.focus();
}

function addText(container, value) {
  String(value || '').split(/\n{2,}/).forEach((paragraph) => {
    const p = document.createElement('p'); p.textContent = paragraph; container.append(p);
  });
}

function addSources(container, citations = []) {
  citations.forEach((citation) => {
    const source = document.createElement(citation.url ? 'a' : 'span');
    source.className = 'source-chip';
    source.textContent = `${citation.source_type === 'external' ? 'External' : 'Knowledge base'} · ${citation.source_name || 'Source'}`;
    if (citation.url) { source.href = citation.url; source.target = '_blank'; source.rel = 'noreferrer'; }
    container.append(source);
  });
}

function renderMessages() {
  thread.querySelectorAll('.message, .error-message, .loading-message').forEach((node) => node.remove());
  welcome.hidden = state.messages.length > 0;
  state.messages.forEach((message) => {
    const item = messageTemplate.content.firstElementChild.cloneNode(true);
    const isUser = message.role === 'user';
    item.classList.add(isUser ? 'user' : 'assistant');
    item.querySelector('.message-label').textContent = isUser ? 'You' : 'AYURIP';
    addText(item.querySelector('.message-content'), message.content);
    if (!isUser) {
      addSources(item.querySelector('.message-meta'), message.citations);
      const trace = item.querySelector('.trace');
      const traceContent = trace.querySelector('div');
      const items = message.trace || [];
      if (items.length) items.forEach((entry) => { const p = document.createElement('p'); p.textContent = `${entry.agent}: ${entry.status}${entry.detail ? ` — ${entry.detail}` : ''}`; traceContent.append(p); });
      else trace.remove();
    } else { item.querySelector('.message-meta').remove(); item.querySelector('.trace').remove(); }
    thread.append(item);
  });
  thread.scrollTop = thread.scrollHeight;
}

function showError(message) { const error = document.createElement('p'); error.className = 'error-message status-note'; error.textContent = message; thread.append(error); }

async function loadSessions() {
  try {
    const sessions = await request('/api/sessions?limit=50'); sessionList.replaceChildren();
    if (!sessions.length) { const empty = document.createElement('p'); empty.className = 'empty-sessions'; empty.textContent = 'No conversations yet'; sessionList.append(empty); return; }
    sessions.forEach((session) => { const button = document.createElement('button'); button.type = 'button'; button.textContent = session.title || 'Untitled'; button.classList.toggle('active', session.id === state.sessionId); button.addEventListener('click', () => loadConversation(session.id)); sessionList.append(button); });
  } catch { sessionList.innerHTML = '<p class="empty-sessions">Conversation history unavailable</p>'; }
}

async function loadConversation(sessionId) {
  try {
    const detail = await request(`/api/sessions/${encodeURIComponent(sessionId)}`); state.sessionId = detail.id; title.textContent = detail.title || 'Conversation';
    state.messages = detail.messages.map((message) => ({ role: message.role, content: message.content, citations: message.answer?.citations || [], status: message.answer?.status, trace: [] }));
    renderMessages(); loadSessions();
  } catch (error) { showError(error.message); }
}

async function sendMessage(text) {
  const message = text.trim(); if (!message) return;
  state.messages.push({ role: 'user', content: message }); messageInput.value = ''; resizeInput(); renderMessages(); sendButton.disabled = true;
  const loading = document.createElement('p'); loading.className = 'loading-message status-note'; loading.textContent = 'Searching evidence and preparing a verified response…'; thread.append(loading);
  try {
    const data = await request('/api/chat', { method: 'POST', body: JSON.stringify({ session_id: state.sessionId, message }) });
    state.sessionId = data.session_id; state.messages.push({ role: 'assistant', content: data.answer, citations: data.citations, status: data.status, trace: data.trace }); title.textContent = 'Conversation'; renderMessages(); await loadSessions();
  } catch (error) { loading.remove(); showError(`Request failed: ${error.message}`); }
  finally { sendButton.disabled = false; messageInput.focus(); }
}

function resizeInput() { messageInput.style.height = 'auto'; messageInput.style.height = `${Math.min(messageInput.scrollHeight, 180)}px`; }

async function loadHealth() {
  try { const health = await request('/api/health'); healthStatus.lastElementChild.textContent = health.status === 'ok' ? 'Knowledge base ready' : 'System degraded'; healthStatus.classList.toggle('degraded', health.status !== 'ok'); }
  catch { healthStatus.lastElementChild.textContent = 'Backend unavailable'; healthStatus.classList.add('degraded'); }
}

document.querySelector('#new-chat').addEventListener('click', resetConversation);
document.querySelector('#refresh-sessions').addEventListener('click', loadSessions);
document.querySelector('#chat-form').addEventListener('submit', (event) => { event.preventDefault(); sendMessage(messageInput.value); });
messageInput.addEventListener('input', resizeInput);
messageInput.addEventListener('keydown', (event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); sendMessage(messageInput.value); } });
document.querySelectorAll('.suggestions button').forEach((button) => button.addEventListener('click', () => sendMessage(button.textContent)));
loadHealth(); loadSessions();
