"""Base Agent class for A2A communication"""

import logging
from typing import Dict, List, Any, Optional, Callable
from datetime import datetime
from abc import ABC, abstractmethod
import json

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Base class for all agents with A2A communication capabilities"""
    
    def __init__(self, name: str, role: str, model=None):
        self.name = name
        self.role = role
        self.model = model
        
        # A2A communication attributes
        self.message_queue: List[Dict] = []
        self.shared_memory: Dict[str, Any] = {}
        self.callbacks: Dict[str, Callable] = {}
        self.execution_history: List[Dict] = []
    
    def register_callback(self, event_name: str, callback: Callable):
        """Register callback for events"""
        if event_name not in self.callbacks:
            self.callbacks[event_name] = []
        self.callbacks[event_name].append(callback)
    
    def emit_event(self, event_name: str, data: Dict = None):
        """Emit an event to trigger callbacks"""
        if event_name in self.callbacks:
            for callback in self.callbacks[event_name]:
                try:
                    callback(data or {})
                except Exception as e:
                    logger.error(f"Error in callback for {event_name}: {e}")
    
    def send_message(self, to_agent: str, message_type: str, content: Any, metadata: Dict = None):
        """Send A2A message to another agent"""
        message = {
            'from': self.name,
            'to': to_agent,
            'type': message_type,
            'content': content,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }
        
        self.message_queue.append(message)
        return message
    
    def receive_message(self, message: Dict) -> Any:
        """Receive and process A2A message"""
        # Store message in history
        self.execution_history.append({
            'action': 'message_received',
            'message': message,
            'timestamp': datetime.now().isoformat()
        })
        
        return message
    
    def update_shared_memory(self, key: str, value: Any):
        """Update shared memory across agents"""
        self.shared_memory[key] = value
        self.emit_event('memory_updated', {'key': key, 'value': value})
    
    def get_from_shared_memory(self, key: str, default: Any = None) -> Any:
        """Get value from shared memory"""
        return self.shared_memory.get(key, default)
    
    def think(self, prompt: str, context: Dict = None) -> str:
        """Use LLM to think through a problem"""
        if not self.model:
            logger.warning(f"No LLM model configured for {self.name}")
            return ""
        
        # Build context string
        context_str = ""
        if context:
            context_str = "Context:\n" + json.dumps(context, indent=2) + "\n\n"
        
        full_prompt = f"""You are {self.name}, a {self.role} in a literature review generation system.
        
{context_str}
Task: {prompt}

Respond concisely and structure your response clearly."""
        
        try:
            response = self.model.generate_content(full_prompt)
            if hasattr(response, 'text'):
                result = response.text
            else:
                result = str(response)
            
            # Log to execution history
            self.execution_history.append({
                'action': 'thought',
                'prompt': prompt,
                'result': result,
                'timestamp': datetime.now().isoformat()
            })
            
            return result if result else ""
        except Exception as e:
            logger.error(f"Error during thinking: {e}", exc_info=True)
            return ""
    
    @abstractmethod
    async def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the agent's main task. Must be implemented by subclasses."""
        pass
    
    def get_execution_summary(self) -> Dict[str, Any]:
        """Get summary of agent's execution"""
        return {
            'agent': self.name,
            'role': self.role,
            'actions_count': len(self.execution_history),
            'messages_sent': len(self.message_queue),
            'history': self.execution_history[-5:] if self.execution_history else []
        }
