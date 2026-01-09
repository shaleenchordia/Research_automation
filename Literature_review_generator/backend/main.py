"""
main.py - Main Entry Point for Literature Review Generator
"""
import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.WARNING,
    format='[%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('literature_review.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Suppress library logs
logging.getLogger("faiss").setLevel(logging.ERROR)
logging.getLogger("uvicorn").setLevel(logging.WARNING)


def check_environment():
    """Check if environment is properly configured"""
    required_vars = ['GOOGLE_API_KEY']
    missing = []
    
    for var in required_vars:
        if not os.getenv(var):
            missing.append(var)
    
    if missing:
        print(f"[ERROR] Missing environment variables: {', '.join(missing)}")
        print(f"        Please add these to your .env file")
        return False
    
    print("[OK] Environment configured correctly")
    return True


def check_mcp_servers():
    """Check if MCP servers are running"""
    import requests
    
    mcp_servers = {
        'ArXiv MCP': os.getenv('ARXIV_MCP_URL', 'http://localhost:8000'),
        'PDF Reader MCP': os.getenv('PDF_MCP_URL', 'http://localhost:8001')
    }
    
    print("\nChecking MCP Servers...")
    all_running = True
    
    for name, url in mcp_servers.items():
        try:
            response = requests.get(f"{url}/health", timeout=2)
            if response.status_code == 200:
                print(f"  [OK] {name} ({url})")
            else:
                print(f"  [WARN] {name} responded with status {response.status_code}")
                all_running = False
        except Exception as e:
            print(f"  [FAIL] {name} not responding at {url}")
            all_running = False
    
    if not all_running:
        print("\n  Warning: Some MCP servers may not be running.")
        print("  Make sure to start them before generating reviews.\n")
    
    return True


def create_directories():
    """Create necessary directories"""
    dirs = ['uploads', 'results', 'vector_db', 'logs']
    
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
    
    print("[OK] Directories ready")


def start_backend():
    """Start the FastAPI backend"""
    import uvicorn
    from backend import app
    
    print("\n" + "="*60)
    print("  Literature Review Generator Backend")
    print("="*60)
    print("\n[OK] Starting server on http://0.0.0.0:8080")
    print("[OK] API Documentation: http://localhost:8080/docs")
    print("[OK] Press CTRL+C to stop\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="warning")


def main():
    """Main entry point"""
    try:
        print("\nInitializing Literature Review Generator...\n")
        
        # Check environment
        if not check_environment():
            return
        
        # Create directories
        create_directories()
        
        # Check MCP servers
        check_mcp_servers()
        
        # Start backend
        start_backend()
        
    except KeyboardInterrupt:
        print("\n\n[OK] Server stopped gracefully")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()