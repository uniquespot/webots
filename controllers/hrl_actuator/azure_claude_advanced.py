"""
Advanced Azure Claude Chat Server
Features: Markdown rendering, syntax highlighting, better artifacts, session management

Installation:
    pip install flask flask-cors anthropic requests markdown pygments

Usage:
    python azure_claude_advanced.py
"""

from flask import Flask, render_template_string, request, jsonify, Response, stream_with_context
from flask_cors import CORS
import os
import json
import requests
import re
from datetime import datetime
from typing import List, Dict, Any, Optional
import logging
import markdown
from pygments import highlight
from pygments.lexers import get_lexer_by_name, guess_lexer
from pygments.formatters import HtmlFormatter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# ============================================
# CONFIGURATION
# ============================================

class Config:
    AZURE_ENDPOINT = os.getenv(
        'AZURE_ANTHROPIC_ENDPOINT',
        'https://your-resource.services.ai.azure.com/anthropic/v1/messages'
    )
    API_KEY = os.getenv('AZURE_ANTHROPIC_API_KEY', '')
    MODEL = os.getenv('AZURE_ANTHROPIC_MODEL', 'claude-sonnet-4-5-20250929')
    ANTHROPIC_VERSION = '2023-06-01'
    MAX_TOKENS = 8000
    TEMPERATURE = 1.0
    
    # Advanced features
    ENABLE_MARKDOWN = True
    ENABLE_SYNTAX_HIGHLIGHTING = True
    SAVE_HISTORY = True
    HISTORY_FILE = 'chat_history.json'

config = Config()

# ============================================
# ENHANCED SYSTEM PROMPT
# ============================================

SYSTEM_PROMPT = """You are Claude, an advanced AI assistant by Anthropic. You excel at providing detailed, comprehensive, and thoughtful responses.

RESPONSE GUIDELINES:
- Provide thorough, well-structured explanations
- Use examples and analogies when helpful
- Break down complex topics into digestible parts
- Cite sources when referencing specific information
- Acknowledge uncertainty when appropriate

ARTIFACTS - Use for substantial, reusable content:

**When to create artifacts:**
1. Code: Any script >15 lines or complete programs
2. Documents: Articles, reports, guides, tutorials
3. Creative content: Stories, poems, scripts
4. Structured data: Tables, lists, templates
5. Interactive content: HTML/CSS/JS pages
6. Visualizations: SVG graphics, charts
7. React components: UI elements, widgets

**Artifact syntax:**
<antArtifact identifier="unique-id" type="artifact-type" language="language-name" title="Descriptive Title">
[content here]
</antArtifact>

**Available types:**
- application/vnd.ant.code (requires language: python, javascript, java, etc.)
- text/markdown (for formatted documents)
- text/html (for web pages)
- image/svg+xml (for graphics)
- application/vnd.ant.react (for React components)
- text/csv (for data tables)
- application/json (for JSON data)

**Best practices:**
- Use descriptive, unique identifiers
- Include meaningful titles
- Specify language for code artifacts
- Keep artifacts focused and complete
- Test code before including it

**Examples:**

Python script:
<antArtifact identifier="data-analyzer" type="application/vnd.ant.code" language="python" title="Data Analysis Script">
import pandas as pd
import matplotlib.pyplot as plt

def analyze_data(filepath):
    df = pd.read_csv(filepath)
    print(df.describe())
    return df
</antArtifact>

HTML page:
<antArtifact identifier="landing-page" type="text/html" title="Modern Landing Page">
<!DOCTYPE html>
<html>
<head><title>Landing Page</title></head>
<body><h1>Welcome</h1></body>
</html>
</antArtifact>

Remember: Be thorough, accurate, and helpful. Users appreciate detailed explanations!"""


# ============================================
# ENHANCED SESSION MANAGEMENT
# ============================================

class EnhancedChatSession:
    """Advanced chat session with persistence and analytics"""
    
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.messages: List[Dict[str, Any]] = []
        self.artifacts: Dict[str, Dict] = {}
        self.created_at = datetime.now()
        self.metadata = {
            'total_tokens': 0,
            'message_count': 0,
            'artifact_count': 0
        }
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add message with metadata"""
        message = {
            'role': role,
            'content': content,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }
        self.messages.append(message)
        self.metadata['message_count'] += 1
    
    def get_api_messages(self) -> List[Dict[str, str]]:
        """Get messages in API format"""
        return [{'role': m['role'], 'content': m['content']} for m in self.messages]
    
    def extract_artifacts(self, text: str) -> Dict[str, Dict]:
        """Extract and parse artifacts"""
        pattern = r'<antArtifact\s+identifier="([^"]+)"\s+type="([^"]+)"(?:\s+language="([^"]*)")?(?:\s+title="([^"]*)")?\s*>(.*?)</antArtifact>'
        matches = re.finditer(pattern, text, re.DOTALL)
        
        artifacts = {}
        for match in matches:
            artifact_id = match.group(1)
            artifact_type = match.group(2)
            language = match.group(3) or ''
            title = match.group(4) or 'Untitled'
            content = match.group(5).strip()
            
            # Apply syntax highlighting for code
            if artifact_type == 'application/vnd.ant.code' and config.ENABLE_SYNTAX_HIGHLIGHTING:
                try:
                    lexer = get_lexer_by_name(language) if language else guess_lexer(content)
                    formatter = HtmlFormatter(style='monokai', cssclass='highlight')
                    highlighted = highlight(content, lexer, formatter)
                    css = formatter.get_style_defs('.highlight')
                except Exception as e:
                    logger.warning(f"Syntax highlighting failed: {e}")
                    highlighted = content
                    css = ''
            else:
                highlighted = content
                css = ''
            
            artifacts[artifact_id] = {
                'id': artifact_id,
                'type': artifact_type,
                'language': language,
                'title': title,
                'content': content,
                'highlighted_content': highlighted,
                'css': css
            }
        
        self.artifacts.update(artifacts)
        self.metadata['artifact_count'] = len(self.artifacts)
        return artifacts
    
    def remove_artifact_tags(self, text: str) -> str:
        """Remove artifact tags, keep references"""
        def replace_artifact(match):
            title = match.group(4) or 'artifact'
            return f"\n\n[See artifact: {title}]\n\n"
        
        pattern = r'<antArtifact\s+identifier="([^"]+)"\s+type="([^"]+)"(?:\s+language="([^"]*)")?(?:\s+title="([^"]*)")?\s*>.*?</antArtifact>'
        return re.sub(pattern, replace_artifact, text, flags=re.DOTALL)
    
    def to_dict(self) -> Dict:
        """Export session as dictionary"""
        return {
            'session_id': self.session_id,
            'messages': self.messages,
            'artifacts': self.artifacts,
            'metadata': self.metadata,
            'created_at': self.created_at.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'EnhancedChatSession':
        """Import session from dictionary"""
        session = cls(data['session_id'])
        session.messages = data.get('messages', [])
        session.artifacts = data.get('artifacts', {})
        session.metadata = data.get('metadata', {})
        session.created_at = datetime.fromisoformat(data.get('created_at', datetime.now().isoformat()))
        return session


# Session storage
sessions: Dict[str, EnhancedChatSession] = {}


def get_session(session_id: str = 'default') -> EnhancedChatSession:
    """Get or create session"""
    if session_id not in sessions:
        sessions[session_id] = EnhancedChatSession(session_id)
        # Try to load from disk
        if config.SAVE_HISTORY:
            load_session(session_id)
    return sessions[session_id]


def save_session(session_id: str):
    """Save session to disk"""
    if not config.SAVE_HISTORY:
        return
    
    try:
        session = sessions.get(session_id)
        if session:
            filepath = f"{config.HISTORY_FILE}.{session_id}"
            with open(filepath, 'w') as f:
                json.dump(session.to_dict(), f, indent=2)
            logger.info(f"Saved session {session_id}")
    except Exception as e:
        logger.error(f"Error saving session: {e}")


def load_session(session_id: str):
    """Load session from disk"""
    if not config.SAVE_HISTORY:
        return
    
    try:
        filepath = f"{config.HISTORY_FILE}.{session_id}"
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
            sessions[session_id] = EnhancedChatSession.from_dict(data)
            logger.info(f"Loaded session {session_id}")
    except Exception as e:
        logger.error(f"Error loading session: {e}")


# ============================================
# API CALLS
# ============================================

def call_azure_anthropic(messages: List[Dict], stream: bool = False):
    """Call Azure Anthropic API"""
    if not config.API_KEY:
        raise ValueError("API key not configured")
    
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
    
    logger.info(f"Request: {len(messages)} messages, stream={stream}")
    
    response = requests.post(
        config.AZURE_ENDPOINT,
        headers=headers,
        json=payload,
        stream=stream,
        timeout=180
    )
    
    response.raise_for_status()
    return response


# ============================================
# MARKDOWN & RENDERING
# ============================================

def render_markdown(text: str) -> str:
    """Convert markdown to HTML"""
    if not config.ENABLE_MARKDOWN:
        return text
    
    return markdown.markdown(
        text,
        extensions=['fenced_code', 'tables', 'nl2br']
    )


# ============================================
# ROUTES
# ============================================

@app.route('/')
def index():
    return render_template_string(ADVANCED_HTML_TEMPLATE)


@app.route('/api/config', methods=['GET'])
def get_config():
    return jsonify({
        'configured': bool(config.API_KEY),
        'model': config.MODEL,
        'max_tokens': config.MAX_TOKENS,
        'features': {
            'markdown': config.ENABLE_MARKDOWN,
            'syntax_highlighting': config.ENABLE_SYNTAX_HIGHLIGHTING,
            'save_history': config.SAVE_HISTORY
        }
    })


@app.route('/api/config', methods=['POST'])
def update_config():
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
    data = request.json
    message = data.get('message', '')
    session_id = data.get('session_id', 'default')
    
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    
    try:
        session = get_session(session_id)
        session.add_message('user', message)
        
        response = call_azure_anthropic(session.get_api_messages(), stream=False)
        response_data = response.json()
        
        # Extract content
        content = ''.join([
            block.get('text', '')
            for block in response_data.get('content', [])
            if block.get('type') == 'text'
        ])
        
        # Process artifacts
        artifacts = session.extract_artifacts(content)
        clean_content = session.remove_artifact_tags(content)
        
        # Render markdown if enabled
        rendered_content = render_markdown(clean_content) if config.ENABLE_MARKDOWN else clean_content
        
        # Add to session with metadata
        usage = response_data.get('usage', {})
        session.add_message('assistant', content, {'usage': usage})
        session.metadata['total_tokens'] += usage.get('output_tokens', 0)
        
        # Save session
        save_session(session_id)
        
        return jsonify({
            'content': clean_content,
            'rendered_content': rendered_content,
            'full_content': content,
            'artifacts': [artifacts[aid] for aid in artifacts],
            'usage': usage,
            'session_metadata': session.metadata
        })
    
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/sessions', methods=['GET'])
def list_sessions():
    """List all sessions"""
    return jsonify({
        'sessions': [
            {
                'id': sid,
                'message_count': s.metadata.get('message_count', 0),
                'created_at': s.created_at.isoformat()
            }
            for sid, s in sessions.items()
        ]
    })


@app.route('/api/history', methods=['GET'])
def get_history():
    session_id = request.args.get('session_id', 'default')
    session = get_session(session_id)
    return jsonify(session.to_dict())


@app.route('/api/clear', methods=['POST'])
def clear_history():
    session_id = request.json.get('session_id', 'default')
    if session_id in sessions:
        del sessions[session_id]
        # Delete saved file
        try:
            filepath = f"{config.HISTORY_FILE}.{session_id}"
            if os.path.exists(filepath):
                os.remove(filepath)
        except:
            pass
    return jsonify({'success': True})


@app.route('/api/export', methods=['GET'])
def export_chat():
    session_id = request.args.get('session_id', 'default')
    session = get_session(session_id)
    
    return Response(
        json.dumps(session.to_dict(), indent=2),
        mimetype='application/json',
        headers={
            'Content-Disposition': f'attachment; filename=chat-{session_id}-{datetime.now().strftime("%Y%m%d-%H%M%S")}.json'
        }
    )


# ============================================
# HTML TEMPLATE (Enhanced)
# ============================================

ADVANCED_HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Advanced Azure Claude Chat</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/themes/prism-tomorrow.min.css" rel="stylesheet" />
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        :root {
            --primary: #667eea;
            --secondary: #764ba2;
            --success: #10b981;
            --danger: #ef4444;
            --dark: #1e293b;
            --light: #f8fafc;
            --border: #e2e8f0;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 1rem;
        }
        
        #app-container {
            display: flex;
            flex-direction: column;
            height: 95vh;
            width: 95vw;
            max-width: 1600px;
            background: white;
            border-radius: 16px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
            color: white;
            padding: 1.5rem 2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        
        .header h1 {
            font-size: 1.75rem;
            font-weight: 700;
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        
        .badge {
            background: rgba(255,255,255,0.2);
            padding: 0.25rem 0.75rem;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        
        .stats {
            display: flex;
            gap: 1.5rem;
            font-size: 0.875rem;
        }
        
        .stat-item {
            display: flex;
            flex-direction: column;
            align-items: center;
        }
        
        .stat-value {
            font-size: 1.25rem;
            font-weight: 700;
        }
        
        .stat-label {
            opacity: 0.8;
            font-size: 0.75rem;
        }
        
        .btn-group {
            display: flex;
            gap: 0.5rem;
        }
        
        .btn {
            padding: 0.625rem 1.25rem;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 0.875rem;
            font-weight: 600;
            transition: all 0.2s;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .btn-primary { background: var(--primary); color: white; }
        .btn-primary:hover { background: #5568d3; transform: translateY(-1px); }
        .btn-secondary { background: rgba(255,255,255,0.2); color: white; }
        .btn-secondary:hover { background: rgba(255,255,255,0.3); }
        .btn-danger { background: var(--danger); color: white; }
        .btn-danger:hover { background: #dc2626; }
        .btn-success { background: var(--success); color: white; }
        
        #messages {
            flex: 1;
            overflow-y: auto;
            padding: 2rem;
            background: var(--light);
        }
        
        .message {
            margin-bottom: 2rem;
            animation: slideIn 0.3s ease-out;
        }
        
        @keyframes slideIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .message-header {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.75rem;
        }
        
        .message-avatar {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.875rem;
        }
        
        .avatar-user {
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
        }
        
        .avatar-assistant {
            background: linear-gradient(135deg, #10b981, #059669);
            color: white;
        }
        
        .message-meta {
            font-size: 0.75rem;
            color: #64748b;
        }
        
        .message-content {
            margin-left: 48px;
            padding: 1.25rem;
            border-radius: 12px;
            line-height: 1.7;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        }
        
        .message.user .message-content {
            background: linear-gradient(135deg, var(--primary), var(--secondary));
            color: white;
        }
        
        .message.assistant .message-content {
            background: white;
            border: 1px solid var(--border);
            color: var(--dark);
        }
        
        .message.assistant .message-content p {
            margin-bottom: 1rem;
        }
        
        .message.assistant .message-content p:last-child {
            margin-bottom: 0;
        }
        
        .artifact {
            margin-top: 1.5rem;
            border: 2px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
            background: white;
            box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        }
        
        .artifact-header {
            background: linear-gradient(to right, #f8fafc, #f1f5f9);
            padding: 1rem 1.5rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 2px solid var(--border);
        }
        
        .artifact-info {
            display: flex;
            align-items: center;
            gap: 1rem;
        }
        
        .artifact-icon {
            width: 32px;
            height: 32px;
            background: var(--primary);
            color: white;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1rem;
        }
        
        .artifact-title {
            font-weight: 700;
            font-size: 1rem;
            color: var(--dark);
        }
        
        .artifact-type {
            font-size: 0.75rem;
            color: #64748b;
            margin-top: 0.25rem;
        }
        
        .artifact-actions {
            display: flex;
            gap: 0.5rem;
        }
        
        .icon-btn {
            padding: 0.5rem;
            border: none;
            background: transparent;
            cursor: pointer;
            border-radius: 6px;
            transition: all 0.2s;
            color: #64748b;
        }
        
        .icon-btn:hover {
            background: #e2e8f0;
            color: var(--primary);
        }
        
        .artifact-content {
            padding: 1.5rem;
            max-height: 500px;
            overflow: auto;
            background: #1e293b;
        }
        
        .artifact-content pre {
            margin: 0;
            background: transparent;
        }
        
        .highlight {
            background: #1e293b !important;
            border-radius: 8px;
            font-size: 0.875rem;
            line-height: 1.6;
        }
        
        .input-container {
            padding: 1.5rem 2rem;
            background: white;
            border-top: 2px solid var(--border);
            box-shadow: 0 -4px 12px rgba(0,0,0,0.05);
        }
        
        .input-wrapper {
            display: flex;
            gap: 1rem;
            max-width: 1200px;
            margin: 0 auto;
        }
        
        #message-input {
            flex: 1;
            padding: 1rem 1.25rem;
            border: 2px solid var(--border);
            border-radius: 12px;
            font-size: 1rem;
            font-family: inherit;
            resize: none;
            transition: all 0.2s;
        }
        
        #message-input:focus {
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.1);
        }
        
        #send-btn {
            padding: 1rem 2rem;
        }
        
        .loading {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            color: #64748b;
        }
        
        .loading-dots {
            display: flex;
            gap: 0.375rem;
        }
        
        .loading-dot {
            width: 8px;
            height: 8px;
            background: var(--primary);
            border-radius: 50%;
            animation: bounce 1.4s infinite ease-in-out both;
        }
        
        .loading-dot:nth-child(1) { animation-delay: -0.32s; }
        .loading-dot:nth-child(2) { animation-delay: -0.16s; }
        
        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0); opacity: 0.5; }
            40% { transform: scale(1); opacity: 1; }
        }
        
        .empty-state {
            text-align: center;
            padding: 4rem 2rem;
            color: #64748b;
        }
        
        .empty-state-icon {
            font-size: 4rem;
            margin-bottom: 1rem;
            opacity: 0.3;
        }
        
        .empty-state h2 {
            font-size: 2rem;
            margin-bottom: 0.75rem;
            color: var(--dark);
        }
        
        .empty-state p {
            font-size: 1.125rem;
            max-width: 500px;
            margin: 0 auto;
        }
        
        #config-modal {
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(0, 0, 0, 0.7);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 1000;
        }
        
        #config-modal.active { display: flex; }
        
        .modal-content {
            background: white;
            padding: 2.5rem;
            border-radius: 16px;
            max-width: 500px;
            width: 90%;
            box-shadow: 0 20px 60px rgba(0,0,0,0.4);
        }
        
        .modal-header {
            margin-bottom: 2rem;
        }
        
        .modal-header h2 {
            font-size: 1.75rem;
            color: var(--dark);
        }
        
        .form-group {
            margin-bottom: 1.5rem;
        }
        
        .form-group label {
            display: block;
            margin-bottom: 0.5rem;
            font-weight: 600;
            color: var(--dark);
        }
        
        .form-group input {
            width: 100%;
            padding: 0.875rem;
            border: 2px solid var(--border);
            border-radius: 8px;
            font-size: 1rem;
            transition: all 0.2s;
        }
        
        .form-group input:focus {
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 4px rgba(102, 126, 234, 0.1);
        }
        
        .input-hint {
            font-size: 0.75rem;
            color: #64748b;
            margin-top: 0.5rem;
        }
        
        .toast {
            position: fixed;
            bottom: 2rem;
            right: 2rem;
            background: var(--success);
            color: white;
            padding: 1rem 1.5rem;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.2);
            display: none;
            align-items: center;
            gap: 0.75rem;
            z-index: 1001;
            animation: slideInRight 0.3s ease-out;
        }
        
        .toast.active { display: flex; }
        
        @keyframes slideInRight {
            from { transform: translateX(100%); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }
    </style>
</head>
<body>
    <div id="config-modal" class="active">
        <div class="modal-content">
            <div class="modal-header">
                <h2>⚙️ Configuration</h2>
            </div>
            <div class="form-group">
                <label for="endpoint">Azure Endpoint URL</label>
                <input type="text" id="endpoint" placeholder="https://your-resource.services.ai.azure.com/anthropic/v1/messages">
                <div class="input-hint">Your Azure AI deployment endpoint</div>
            </div>
            <div class="form-group">
                <label for="api-key">API Key</label>
                <input type="password" id="api-key" placeholder="Enter your API key">
                <div class="input-hint">Find this in Azure AI Studio</div>
            </div>
            <div class="form-group">
                <label for="model">Model</label>
                <input type="text" id="model" value="claude-sonnet-4-5-20250929">
                <div class="input-hint">Your deployed model name</div>
            </div>
            <button onclick="saveConfig()" class="btn btn-primary" style="width: 100%; padding: 1rem;">
                🚀 Save & Start Chatting
            </button>
        </div>
    </div>

    <div id="app-container">
        <div class="header">
            <div>
                <h1>
                    🤖 Azure Claude
                    <span class="badge">Advanced</span>
                </h1>
            </div>
            <div class="stats">
                <div class="stat-item">
                    <div class="stat-value" id="msg-count">0</div>
                    <div class="stat-label">Messages</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value" id="art-count">0</div>
                    <div class="stat-label">Artifacts</div>
                </div>
            </div>
            <div class="btn-group">
                <button onclick="showConfig()" class="btn btn-secondary">⚙️ Settings</button>
                <button onclick="exportChat()" class="btn btn-secondary">📥 Export</button>
                <button onclick="clearChat()" class="btn btn-danger">🗑️ Clear</button>
            </div>
        </div>
        
        <div id="messages">
            <div class="empty-state">
                <div class="empty-state-icon">💭</div>
                <h2>Ready to Chat</h2>
                <p>I'm Claude, your advanced AI assistant. Ask me anything and I'll provide detailed, thoughtful responses with artifacts when appropriate.</p>
            </div>
        </div>
        
        <div class="input-container">
            <div class="input-wrapper">
                <textarea 
                    id="message-input" 
                    placeholder="Ask Claude anything... (Shift+Enter for new line)" 
                    rows="1"
                    onkeydown="handleKeyDown(event)"
                ></textarea>
                <button id="send-btn" onclick="sendMessage()" class="btn btn-success">
                    ▶️ Send
                </button>
            </div>
        </div>
    </div>

    <div id="toast" class="toast">
        <span id="toast-message"></span>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/components/prism-core.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/prism/1.29.0/plugins/autoloader/prism-autoloader.min.js"></script>
    
    <script>
        let isLoading = false;
        let sessionMetadata = { message_count: 0, artifact_count: 0 };
        
        const messagesContainer = document.getElementById('messages');
        const messageInput = document.getElementById('message-input');
        
        // Auto-resize textarea
        messageInput.addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = (this.scrollHeight) + 'px';
        });
        
        // Check config
        fetch('/api/config')
            .then(r => r.json())
            .then(data => {
                if (data.configured) {
                    document.getElementById('config-modal').classList.remove('active');
                }
            });
        
        function saveConfig() {
            const config = {
                endpoint: document.getElementById('endpoint').value,
                api_key: document.getElementById('api-key').value,
                model: document.getElementById('model').value
            };
            
            if (!config.endpoint || !config.api_key) {
                showToast('Please fill in all fields', false);
                return;
            }
            
            fetch('/api/config', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(config)
            })
            .then(r => r.json())
            .then(() => {
                document.getElementById('config-modal').classList.remove('active');
                showToast('Configuration saved!', true);
            })
            .catch(err => showToast('Error: ' + err, false));
        }
        
        function showConfig() {
            document.getElementById('config-modal').classList.add('active');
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
            
            const emptyState = messagesContainer.querySelector('.empty-state');
            if (emptyState) emptyState.remove();
            
            addMessage('user', message);
            messageInput.value = '';
            messageInput.style.height = 'auto';
            
            isLoading = true;
            showLoading();
            
            fetch('/api/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({message})
            })
            .then(r => r.json())
            .then(data => {
                hideLoading();
                isLoading = false;
                
                if (data.error) {
                    showToast('Error: ' + data.error, false);
                } else {
                    addMessage('assistant', data.rendered_content || data.content, data.artifacts);
                    if (data.session_metadata) {
                        updateStats(data.session_metadata);
                    }
                }
            })
            .catch(err => {
                hideLoading();
                isLoading = false;
                showToast('Error: ' + err, false);
            });
        }
        
        function addMessage(role, content, artifacts = []) {
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${role}`;
            
            const avatar = role === 'user' ? 'U' : 'C';
            const avatarClass = role === 'user' ? 'avatar-user' : 'avatar-assistant';
            const roleName = role === 'user' ? 'You' : 'Claude';
            
            let html = `
                <div class="message-header">
                    <div class="message-avatar ${avatarClass}">${avatar}</div>
                    <div class="message-meta">
                        <strong>${roleName}</strong> • ${new Date().toLocaleTimeString()}
                    </div>
                </div>
                <div class="message-content">
                    ${content}
            `;
            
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
            const icon = getArtifactIcon(artifact.type);
            return `
                <div class="artifact">
                    <div class="artifact-header">
                        <div class="artifact-info">
                            <div class="artifact-icon">${icon}</div>
                            <div>
                                <div class="artifact-title">${escapeHtml(artifact.title)}</div>
                                <div class="artifact-type">${escapeHtml(artifact.type)}${artifact.language ? ' • ' + artifact.language : ''}</div>
                            </div>
                        </div>
                        <div class="artifact-actions">
                            <button class="icon-btn" onclick="copyArtifact('${artifact.id}')" title="Copy">
                                📋
                            </button>
                            <button class="icon-btn" onclick="downloadArtifact('${artifact.id}')" title="Download">
                                💾
                            </button>
                        </div>
                    </div>
                    <div class="artifact-content" id="${artifact.id}">
                        ${artifact.highlighted_content || '<pre><code>' + escapeHtml(artifact.content) + '</code></pre>'}
                    </div>
                    ${artifact.css ? '<style>' + artifact.css + '</style>' : ''}
                </div>
            `;
        }
        
        function getArtifactIcon(type) {
            if (type.includes('code')) return '💻';
            if (type.includes('html')) return '🌐';
            if (type.includes('markdown')) return '📝';
            if (type.includes('svg')) return '🎨';
            return '📄';
        }
        
        function showLoading() {
            const loadingDiv = document.createElement('div');
            loadingDiv.id = 'loading-indicator';
            loadingDiv.className = 'message assistant';
            loadingDiv.innerHTML = `
                <div class="message-header">
                    <div class="message-avatar avatar-assistant">C</div>
                    <div class="message-meta"><strong>Claude</strong></div>
                </div>
                <div class="message-content">
                    <div class="loading">
                        <div class="loading-dots">
                            <div class="loading-dot"></div>
                            <div class="loading-dot"></div>
                            <div class="loading-dot"></div>
                        </div>
                        <span>Claude is thinking...</span>
                    </div>
                </div>
            `;
            messagesContainer.appendChild(loadingDiv);
            scrollToBottom();
        }
        
        function hideLoading() {
            const loading = document.getElementById('loading-indicator');
            if (loading) loading.remove();
        }
        
        function updateStats(metadata) {
            document.getElementById('msg-count').textContent = metadata.message_count || 0;
            document.getElementById('art-count').textContent = metadata.artifact_count || 0;
        }
        
        function copyArtifact(id) {
            const artifact = document.getElementById(id);
            const code = artifact.querySelector('code');
            if (code) {
                navigator.clipboard.writeText(code.textContent);
                showToast('Copied to clipboard!', true);
            }
        }
        
        function downloadArtifact(id) {
            // Implementation for downloading artifacts
            showToast('Download feature coming soon!', true);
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
                        <div class="empty-state-icon">💭</div>
                        <h2>Ready to Chat</h2>
                        <p>Start a new conversation with Claude.</p>
                    </div>
                `;
                updateStats({ message_count: 0, artifact_count: 0 });
                showToast('Chat cleared!', true);
            });
        }
        
        function exportChat() {
            window.location.href = '/api/export';
        }
        
        function showToast(message, success = true) {
            const toast = document.getElementById('toast');
            const toastMessage = document.getElementById('toast-message');
            toastMessage.textContent = message;
            toast.style.background = success ? '#10b981' : '#ef4444';
            toast.classList.add('active');
            setTimeout(() => toast.classList.remove('active'), 3000);
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
        
        function scrollToBottom() {
            messagesContainer.scrollTop = messagesContainer.scrollHeight;
        }
        
        // Focus input on load
        messageInput.focus();
    </script>
</body>
</html>
"""


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 Advanced Azure Claude Chat Server")
    print("="*70)
    print(f"\n📍 Server: http://localhost:5000")
    print(f"\n⚙️  Configuration:")
    print(f"   Endpoint: {config.AZURE_ENDPOINT}")
    print(f"   API Key: {'✓ Configured' if config.API_KEY else '✗ Configure in UI'}")
    print(f"   Model: {config.MODEL}")
    print(f"   Max Tokens: {config.MAX_TOKENS}")
    print(f"\n✨ Features:")
    print(f"   • Markdown rendering: {config.ENABLE_MARKDOWN}")
    print(f"   • Syntax highlighting: {config.ENABLE_SYNTAX_HIGHLIGHTING}")
    print(f"   • History persistence: {config.SAVE_HISTORY}")
    print("\n" + "="*70 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False)