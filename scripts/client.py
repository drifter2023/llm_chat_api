"""
Simple Test Client

For testing the LLM Chat API service.
"""

import httpx
import asyncio


async def test_chat_api():
    """Test the chat API"""

    base_url = "http://localhost:8000"

    # trust_env=False disables system proxy to avoid local connections being intercepted
    async with httpx.AsyncClient(trust_env=False) as client:
        # 1. Test health check
        print("=" * 50)
        print("1. Test Health Check (GET /)")
        print("=" * 50)

        response = await client.get(f"{base_url}/")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        print()

        # 2. Test get models list
        print("=" * 50)
        print("2. Test Get Models List (GET /models)")
        print("=" * 50)

        response = await client.get(f"{base_url}/models")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
        print()

        # 3. Test chat endpoint
        print("=" * 50)
        print("3. Test Chat Endpoint (POST /chat)")
        print("=" * 50)

        chat_request = {
            "prompt": "Hello! What is Python?",
            "model": "gpt-3.5-turbo",
            "max_tokens": 100
        }

        print(f"Request: {chat_request}")

        response = await client.post(
            f"{base_url}/chat",
            json=chat_request,
            timeout=30.0  # LLM response may be slow
        )

        print(f"Status: {response.status_code}")

        if response.status_code == 200:
            result = response.json()
            print(f"\nLLM Response:")
            print(f"  Text: {result['text']}")
            print(f"  Model: {result['model']}")
            print(f"  Usage: {result['usage']}")
        else:
            print(f"Error: {response.text}")


def interactive_chat():
    """Interactive chat client"""
    import httpx

    base_url = "http://localhost:8000"

    print("=" * 50)
    print("LLM Chat Client (type 'quit' to exit)")
    print("=" * 50)

    while True:
        prompt = input("\nYou: ").strip()

        if prompt.lower() in ['quit', 'exit', 'q']:
            print("Bye!")
            break

        if not prompt:
            continue

        try:
            # trust_env=False disables system proxy to avoid local connections being intercepted
            with httpx.Client(trust_env=False) as client:
                response = client.post(
                    f"{base_url}/chat",
                    json={"prompt": prompt},
                    timeout=60.0
                )

                if response.status_code == 200:
                    result = response.json()
                    print(f"\nAssistant: {result['text']}")
                    print(f"  (tokens: {result['usage']['total_tokens']})")
                else:
                    try:
                        error_data = response.json()
                        error_msg = error_data.get('detail', response.text)
                    except Exception:
                        error_msg = response.text or f"HTTP {response.status_code}"
                    print(f"\nError: {error_msg}")

        except httpx.ConnectError:
            print("\nError: Cannot connect to server. Make sure it's running (python main.py)")
        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    import sys

    try:
        if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
            # Interactive mode
            interactive_chat()
        else:
            # Auto test mode
            asyncio.run(test_chat_api())
    except KeyboardInterrupt:
        print("\nBye!")
        sys.exit(0)
