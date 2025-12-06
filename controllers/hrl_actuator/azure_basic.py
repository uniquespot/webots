"""
Azure Claude Chat Server - Standalone Application
A complete web-based chat interface for Azure Anthropic API

Installation:
    pip install flask flask-cors anthropic requests

Usage:
    1. Set environment variables or edit the config section
    2. Run: python azure_claude_server.py
    3. Open: http://localhost:5000
"""

from flask import Flask, render_template_string, request, jsonify, Response, stream_with_context
from flask_cors import CORS
import os
import json
import requests
import re
from datetime import datetime
from typing import List, Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# ============================================
# CONFIGURATION
# ============================================

class Config:
    """Configuration for Azure Anthropic API"""
    AZURE_ENDPOINT = os.getenv(
        'AZURE_ANTHROPIC_ENDPOINT',
        'https://your-resource.services.ai.azure.com/anthropic/v1/messages'
    )
    API_KEY = os.getenv('AZURE_ANTHROPIC_API_KEY', '')
    MODEL = os.getenv('AZURE_ANTHROPIC_MODEL', 'claude-sonnet-4-5-20250929')
    ANTHROPIC_VERSION = '2023-06-01'
    MAX_TOKENS = 8000
    TEMPERATURE = 1.0

config = Config()

# ============================================
# CHAT HISTORY MANAGEMENT
# ============================================

class ChatSession:
    """Manages chat history for a session"""
    def __init__(self):
        self.messages: List[Dict[str, str]] = []
        self.artifacts: Dict[str, Dict] = {}
        self.created_at = datetime.now()
    
    def add_message(self, role: str, content: str):
        """Add a message to history"""
        self.messages.append({
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat()
        })
    
    def get_api_messages(self) -> List[Dict[str, str]]:
        """Get messages in API format (without timestamps)"""
        return [{'role': m['role'], 'content': m['content']} for m in self.messages]
    
    def extract_artifacts(self, text: str) -> Dict[str, Dict]:
        """Extract artifacts from response text"""
        pattern = r'<antArtifact[^>]*identifier="([^"]+)"[^>]*type="([^"]+)"[^>]*(?:language="([^"]*)")?[^>]*title="([^"]*)"[^>]*>(.*?)</antArtifact>'
        matches = re.finditer(pattern, text, re.DOTALL)
        
        artifacts = {}
        for match in matches:
            artifact_id = match.group(1)
            artifacts[artifact_id] = {
                'id': artifact_id,
                'type': match.group(2),
                'language': match.group(3) or '',
                'title': match.group(4),
                'content': match.group(5).strip()
            }
        
        self.artifacts.update(artifacts)
        return artifacts
    
    def remove_artifact_tags(self, text: str) -> str:
        """Remove artifact tags from text"""
        return re.sub(r'<antArtifact[^>]*>.*?</antArtifact>', '', text, flags=re.DOTALL)


# Global sessions storage (in production, use Redis or database)
sessions = {}

def get_session(session_id: str = 'default') -> ChatSession:
    """Get or create a chat session"""
    if session_id not in sessions:
        sessions[session_id] = ChatSession()
    return sessions[session_id]


# ============================================
# SYSTEM PROMPT FOR BETTER RESPONSES
# ============================================

SYSTEM_PROMPT = """You are Claude, a helpful, harmless, and honest AI assistant created by Anthropic.

You should provide detailed, comprehensive, and thoughtful responses. Don't hold back on information - users want thorough explanations.

IMPORTANT: When appropriate, use artifacts for substantial content:

**When to use artifacts:**
- Code snippets longer than 15 lines
- Complete programs or scripts
- HTML/CSS/JavaScript web pages
- Documents, articles, or creative writing
- Structured content like reports, guides, or tutorials
- SVG images or visualizations
- React components

**Artifact format:**
<antArtifact identifier="unique-id-here" type="artifact-type" language="language" title="Descriptive Title">
content goes here
</antArtifact>

**Available artifact types:**
- application/vnd.ant.code (for code, requires language attribute)
- text/markdown (for markdown documents)
- text/html (for HTML pages)
- image/svg+xml (for SVG graphics)
- application/vnd.ant.react (for React components)

**Example:**
<antArtifact identifier="hello-python" type="application/vnd.ant.code" language="python" title="Hello World Script">
def greet(name):
    print(f"Hello, {name}!")

if __name__ == "__main__":
    greet("World")
</antArtifact>

Remember:
- Be thorough and detailed in explanations
- Use artifacts for substantial, reusable content
- Provide working, complete code examples
- Format responses clearly with proper structure
- Ask clarifying questions when needed"""


# ============================================
# API INTERACTION
# ============================================

def call_azure_anthropic(messages: List[Dict], stream: bool = False):
    """Call Azure Anthropic API"""
    
    if not config.API_KEY or config.API_KEY == '':
        raise ValueError("API key not configured. Set AZURE_ANTHROPIC_API_KEY environment variable.")
    
    headers = {
        'x-api-key': config.API_KEY,
        'Content-Type': 'application/json',
        'anthropic-version': config.ANTHROPIC_VERSION
    }
    
    payload = {
        'model': config.MODEL,
        'max_tokens': config.MAX_TOKENS,
        'temperature': config.TEMPERATURE,
        'messages': messages,
        'system': SYSTEM_PROMPT,
        'stream': stream
    }
    
    logger.info(f"Sending request to {config.AZURE_ENDPOINT}")
    logger.info(f"Model: {config.MODEL}, Max tokens: {config.MAX_TOKENS}")
    
    response = requests.post(
        config.AZURE_ENDPOINT,
        headers=headers,
        json=payload,
        stream=stream,
        timeout=120
    )
    
    response.raise_for_status()
    return response


# ============================================
# ROUTES
# ============================================

@app.route('/')
def index():
    """Serve the main chat interface"""
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/config', methods=['GET'])
def get_config():
    """Get current configuration status"""
    return jsonify({
        'configured': bool(config.API_KEY and config.API_KEY != ''),
        'model': config.MODEL,
        'max_tokens': config.MAX_TOKENS,
        'endpoint': config.AZURE_ENDPOINT.split('/anthropic')[0] + '/...'  # Partial for security
    })


@app.route('/api/config', methods=['POST'])
def update_config():
    """Update configuration"""
    data = request.json
    
    if 'endpoint' in data:
        config.AZURE_ENDPOINT = data['endpoint']
    if 'api_key' in data:
        config.API_KEY = data['api_key']
    if 'model' in data:
        config.MODEL = data['model']
    
    return jsonify({'success': True})


@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages"""
    data = request.json
    message = data.get('message', '')
    session_id = data.get('session_id', 'default')
    stream = data.get('stream', False)
    
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    
    try:
        session = get_session(session_id)
        session.add_message('user', message)
        
        if stream:
            return Response(
                stream_with_context(stream_response(session)),
                mimetype='text/event-stream'
            )
        else:
            return non_stream_response(session)
    
    except Exception as e:
        logger.error(f"Error in chat: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


def stream_response(session: ChatSession):
    """Stream response from API"""
    try:
        response = call_azure_anthropic(session.get_api_messages(), stream=True)
        
        full_content = ""
        
        for line in response.iter_lines():
            if not line:
                continue
            
            line = line.decode('utf-8')
            
            if line.startswith('data: '):
                data_str = line[6:]
                
                if data_str == '[DONE]':
                    break
                
                try:
                    data = json.loads(data_str)
                    
                    if data.get('type') == 'content_block_delta':
                        delta = data.get('delta', {})
                        text = delta.get('text', '')
                        if text:
                            full_content += text
                            yield f"data: {json.dumps({'content': text})}\n\n"
                    
                    elif data.get('type') == 'message_stop':
                        # Extract artifacts before sending final message
                        artifacts = session.extract_artifacts(full_content)
                        clean_content = session.remove_artifact_tags(full_content)
                        
                        session.add_message('assistant', full_content)
                        
                        yield f"data: {json.dumps({'done': True, 'artifacts': list(artifacts.keys())})}\n\n"
                
                except json.JSONDecodeError:
                    continue
    
    except Exception as e:
        logger.error(f"Streaming error: {str(e)}", exc_info=True)
        yield f"data: {json.dumps({'error': str(e)})}\n\n"


def non_stream_response(session: ChatSession):
    """Get non-streaming response"""
    response = call_azure_anthropic(session.get_api_messages(), stream=False)
    data = response.json()
    
    content = ''.join([
        block.get('text', '') 
        for block in data.get('content', []) 
        if block.get('type') == 'text'
    ])
    
    artifacts = session.extract_artifacts(content)
    clean_content = session.remove_artifact_tags(content)
    
    session.add_message('assistant', content)
    
    return jsonify({
        'content': clean_content,
        'full_content': content,
        'artifacts': [artifacts[aid] for aid in artifacts],
        'usage': data.get('usage', {})
    })


@app.route('/api/history', methods=['GET'])
def get_history():
    """Get chat history"""
    session_id = request.args.get('session_id', 'default')
    session = get_session(session_id)
    
    return jsonify({
        'messages': session.messages,
        'artifacts': session.artifacts
    })


@app.route('/api/clear', methods=['POST'])
def clear_history():
    """Clear chat history"""
    session_id = request.json.get('session_id', 'default')
    if session_id in sessions:
        del sessions[session_id]
    return jsonify({'success': True})


@app.route('/api/export', methods=['GET'])
def export_chat():
    """Export chat history"""
    session_id = request.args.get('session_id', 'default')
    session = get_session(session_id)
    
    export_data = {
        'messages': session.messages,
        'artifacts': session.artifacts,
        'exported_at': datetime.now().isoformat()
    }
    
    return Response(
        json.dumps(export_data, indent=2),
        mimetype='application/json',
        headers={'Content-Disposition': f'attachment; filename=chat-{session_id}-{datetime.now().strftime("%Y%m%d-%H%M%S")}.json'}
    )


# ============================================
# HTML TEMPLATE
# ============================================

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Azure Claude Chat</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        
        #config-modal {
            background: white;
            padding: 2rem;
            border-radius: 12px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            max-width: 500px;
            width: 90%;
        }
        
        #chat-container {
            display: none;
            flex-direction: column;
            height: 90vh;
            width: 90vw;
            max-width: 1400px;
            background: white;
            border-radius: 12px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        
        #chat-container.active {
            display: flex;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .header h1 {
            font-size: 1.5rem;
            font-weight: 600;
        }
        
        .header-buttons {
            display: flex;
            gap: 0.5rem;
        }
        
        .btn {
            padding: 0.5rem 1rem;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 0.875rem;
            font-weight: 500;
            transition: all 0.2s;
        }
        
        .btn-primary {
            background: #667eea;
            color: white;
        }
        
        .btn-primary:hover {
            background: #5568d3;
        }
        
        .btn-secondary {
            background: rgba(255,255,255,0.2);
            color: white;
        }
        
        .btn-secondary:hover {
            background: rgba(255,255,255,0.3);
        }
        
        .btn-danger {
            background: #ef4444;
            color: white;
        }
        
        .btn-danger:hover {
            background: #dc2626;
        }
        
        #messages {
            flex: 1;
            overflow-y: auto;
            padding: 2rem;
            background: #f8fafc;
        }
        
        .message {
            margin-bottom: 1.5rem;
            display: flex;
            gap: 1rem;
        }
        
        .message.user {
            justify-content: flex-end;
        }
        
        .message-content {
            max-width: 70%;
            padding: 1rem 1.25rem;
            border-radius: 12px;
            line-height: 1.6;
        }
        
        .message.user .message-content {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        .message.assistant .message-content {
            background: white;
            border: 1px solid #e2e8f0;
            color: #1e293b;
        }
        
        .message.error .message-content {
            background: #fee2e2;
            border: 1px solid #fecaca;
            color: #991b1b;
        }
        
        .artifact {
            margin-top: 1rem;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            overflow: hidden;
            background: white;
        }
        
        .artifact-header {
            background: #f1f5f9;
            padding: 0.75rem 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #e2e8f0;
        }
        
        .artifact-title {
            font-weight: 600;
            font-size: 0.875rem;
        }
        
        .artifact-type {
            font-size: 0.75rem;
            color: #64748b;
            margin-left: 0.5rem;
        }
        
        .artifact-content {
            padding: 1rem;
            max-height: 400px;
            overflow: auto;
        }
        
        .artifact-content pre {
            background: #1e293b;
            color: #e2e8f0;
            padding: 1rem;
            border-radius: 6px;
            overflow-x: auto;
            font-size: 0.875rem;
            line-height: 1.5;
        }
        
        .artifact-content code {
            font-family: 'Monaco', 'Menlo', 'Ubuntu Mono', monospace;
        }
        
        .input-container {
            padding: 1.5rem;
            background: white;
            border-top: 1px solid #e2e8f0;
        }
        
        .input-wrapper {
            display: flex;
            gap: 0.75rem;
            max-width: 1000px;
            margin: 0 auto;
        }
        
        #message-input {
            flex: 1;
            padding: 0.875rem 1rem;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            font-size: 1rem;
            font-family: inherit;
            resize: none;
            max-height: 150px;
        }
        
        #message-input:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        #send-btn {
            padding: 0.875rem 1.5rem;
        }
        
        .loading {
            display: flex;
            gap: 0.5rem;
            padding: 1rem;
            color: #64748b;
        }
        
        .loading-dot {
            width: 8px;
            height: 8px;
            background: #94a3b8;
            border-radius: 50%;
            animation: bounce 1.4s infinite ease-in-out both;
        }
        
        .loading-dot:nth-child(1) { animation-delay: -0.32s; }
        .loading-dot:nth-child(2) { animation-delay: -0.16s; }
        
        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0); }
            40% { transform: scale(1); }
        }
        
        .form-group {
            margin-bottom: 1.5rem;
        }
        
        .form-group label {
            display: block;
            margin-bottom: 0.5rem;
            font-weight: 500;
            color: #1e293b;
        }
        
        .form-group input {
            width: 100%;
            padding: 0.75rem;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            font-size: 1rem;
        }
        
        .form-group input:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        .empty-state {
            text-align: center;
            padding: 4rem 2rem;
            color: #64748b;
        }
        
        .empty-state h2 {
            font-size: 1.5rem;
            margin-bottom: 0.5rem;
            color: #1e293b;
        }
        
        .copy-btn {
            padding: 0.25rem 0.5rem;
            font-size: 0.75rem;
            background: #667eea;
            color: white;
            border: none;
            border-radius: 4px;
            cursor: pointer;
        }
        
        .copy-btn:hover {
            background: #5568d3;
        }
    </style>
</head>
<body>
    <!-- Configuration Modal -->
    <div id="config-modal">
        <h2 style="margin-bottom: 1.5rem; color: #1e293b;">Azure Claude Configuration</h2>
        <div class="form-group">
            <label for="endpoint">Azure Endpoint URL</label>
            <input type="text" id="endpoint" placeholder="https://your-resource.services.ai.azure.com/anthropic/v1/messages">
        </div>
        <div class="form-group">
            <label for="api-key">API Key</label>
            <input type="password" id="api-key" placeholder="Your Azure API key">
        </div>
        <div class="form-group">
            <label for="model">Model</label>
            <input type="text" id="model" value="claude-sonnet-4-5-20250929">
        </div>
        <button onclick="saveConfig()" class="btn btn-primary" style="width: 100%; padding: 0.875rem;">
            Save & Start Chatting
        </button>
    </div>

    <!-- Chat Container -->
    <div id="chat-container">
        <div class="header">
            <h1>Azure Claude Chat</h1>
            <div class="header-buttons">
                <button onclick="showConfig()" class="btn btn-secondary">Settings</button>
                <button onclick="exportChat()" class="btn btn-secondary">Export</button>
                <button onclick="clearChat()" class="btn btn-danger">Clear</button>
            </div>
        </div>
        
        <div id="messages">
            <div class="empty-state">
                <h2>Start a conversation</h2>
                <p>Ask me anything! I can provide detailed explanations, write code, and create artifacts.</p>
            </div>
        </div>
        
        <div class="input-container">
            <div class="input-wrapper">
                <textarea 
                    id="message-input" 
                    placeholder="Ask Claude anything..." 
                    rows="1"
                    onkeydown="handleKeyDown(event)"
                ></textarea>
                <button id="send-btn" onclick="sendMessage()" class="btn btn-primary">
                    Send
                </button>
            </div>
            <p style="text-align: center; margin-top: 0.5rem; font-size: 0.75rem; color: #64748b;">
                Max tokens: 8000 • Shift+Enter for new line
            </p>
        </div>
    </div>

    <script>
        let isLoading = false;
        const messagesContainer = document.getElementById('messages');
        const messageInput = document.getElementById('message-input');

        // Auto-resize textarea
        messageInput.addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = (this.scrollHeight) + 'px';
        });

        // Check config on load
        fetch('/api/config')
            .then(r => r.json())
            .then(data => {
                if (data.configured) {
                    document.getElementById('config-modal').style.display = 'none';
                    document.getElementById('chat-container').classList.add('active');
                }
            });

        function saveConfig() {
            const config = {
                endpoint: document.getElementById('endpoint').value,
                api_key: document.getElementById('api-key').value,
                model: document.getElementById('model').value
            };

            if (!config.endpoint || !config.api_key) {
                alert('Please fill in all fields');
                return;
            }

            fetch('/api/config', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(config)
            })
            .then(r => r.json())
            .then(() => {
                document.getElementById('config-modal').style.display = 'none';
                document.getElementById('chat-container').classList.add('active');
            })
            .catch(err => alert('Error saving config: ' + err));
        }

        function showConfig() {
            document.getElementById('chat-container').classList.remove('active');
            document.getElementById('config-modal').style.display = 'block';
        }

        function handleKeyDown(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        }

        function sendMessage() {
            const message = messageInput.value.trim();
            if (!message || isLoading) return;

            // Clear empty state
            const emptyState = messagesContainer.querySelector('.empty-state');
            if (emptyState) emptyState.remove();

            // Add user message
            addMessage('user', message);
            messageInput.value = '';
            messageInput.style.height = 'auto';

            // Show loading
            isLoading = true;
            const loadingDiv = document.createElement('div');
            loadingDiv.className = 'message assistant';
            loadingDiv.innerHTML = `
                <div class="message-content">
                    <div class="loading">
                        <div class="loading-dot"></div>
                        <div class="loading-dot"></div>
                        <div class="loading-dot"></div>
                        <span style="margin-left: 0.5rem;">Claude is thinking...</span>
                    </div>
                </div>
            `;
            messagesContainer.appendChild(loadingDiv);
            scrollToBottom();

            // Send request
            fetch('/api/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({message: message})
            })
            .then(r => r.json())
            .then(data => {
                loadingDiv.remove();
                isLoading = false;

                if (data.error) {
                    addMessage('error', data.error);
                } else {
                    addMessage('assistant', data.content, data.artifacts);
                }
            })
            .catch(err => {
                loadingDiv.remove();
                isLoading = false;
                addMessage('error', 'Error: ' + err.message);
            });
        }

        function addMessage(role, content, artifacts = []) {
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${role}`;
            
            let html = `<div class="message-content">${escapeHtml(content)}`;
            
            if (artifacts && artifacts.length > 0) {
                artifacts.forEach(artifact => {
                    html += renderArtifact(artifact);
                });
            }
            
            html += '</div>';
            messageDiv.innerHTML = html;
            messagesContainer.appendChild(messageDiv);
            scrollToBottom();
        }

        function renderArtifact(artifact) {
            const escapedContent = escapeHtml(artifact.content);
            return `
                <div class="artifact">
                    <div class="artifact-header">
                        <div>
                            <span class="artifact-title">${escapeHtml(artifact.title)}</span>
                            <span class="artifact-type">${escapeHtml(artifact.type)}</span>
                        </div>
                        <button class="copy-btn" onclick="copyArtifact('${artifact.id}')">Copy</button>
                    </div>
                    <div class="artifact-content" id="${artifact.id}">
                        ${artifact.type === 'text/html' ? 
                            `<iframe srcdoc="${escapeHtml(artifact.content)}" style="width: 100%; height: 400px; border: none;"></iframe>` :
                            `<pre><code>${escapedContent}</code></pre>`
                        }
                    </div>
                </div>
            `;
        }

        function copyArtifact(id) {
            const artifact = document.getElementById(id);
            const code = artifact.querySelector('code');
            if (code) {
                navigator.clipboard.writeText(code.textContent);
                alert('Copied to clipboard!');
            }
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }

        function scrollToBottom() {
            messagesContainer.scrollTop = messagesContainer.scrollHeight;
        }

        function clearChat() {
            if (!confirm('Clear all messages?')) return;
            
            fetch('/api/clear', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({})
            })
            .then(() => {
                messagesContainer.innerHTML = `
                    <div class="empty-state">
                        <h2>Start a conversation</h2>
                        <p>Ask me anything! I can provide detailed explanations, write code, and create artifacts.</p>
                    </div>
                `;
            });
        }

        function exportChat() {
            window.location.href = '/api/export';
        }
    </script>
</body>
</html>
"""


# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Azure Claude Chat Server")
    print("="*60)
    print(f"\nServer starting on http://localhost:5000")
    print("\nConfiguration:")
    print(f"  Endpoint: {config.AZURE_ENDPOINT}")
    print(f"  API Key: {'✓ Configured' if config.API_KEY else '✗ Not set (configure in UI)'}")
    print(f"  Model: {config.MODEL}")
    print(f"  Max Tokens: {config.MAX_TOKENS}")
    print("\nTo configure, either:")
    print("  1. Set environment variables before running")
    print("  2. Use the web interface configuration")
    print("\nPress Ctrl+C to stop\n")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)