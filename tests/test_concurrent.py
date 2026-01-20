"""
Concurrent Request Test

Tests that the FastAPI server handles multiple requests concurrently (non-blocking).
If async/await is working correctly, concurrent requests should complete in roughly
the same time as a single request, not sequentially.

Usage:
    1. Start the server: python -m app.main
    2. Run this test: python -m tests.test_concurrent
"""

import asyncio
import httpx
import time


async def make_request(client: httpx.AsyncClient, request_id: int) -> dict:
    """Make a single chat request and measure its duration"""
    start = time.time()

    response = await client.post(
        "http://localhost:8000/chat",
        json={
            "prompt": f"Say exactly: 'Response {request_id}'",
            "max_tokens": 20
        },
        timeout=60.0
    )

    elapsed = time.time() - start

    return {
        "request_id": request_id,
        "elapsed": elapsed,
        "status_code": response.status_code,
        "success": response.status_code == 200
    }


async def test_concurrent_requests(num_requests: int = 5):
    """
    Test that multiple requests are handled concurrently.

    If non-blocking: total_time ≈ max(individual_times)
    If blocking: total_time ≈ sum(individual_times)
    """
    print(f"\nSending {num_requests} concurrent requests...")
    print("=" * 50)

    async with httpx.AsyncClient(trust_env=False) as client:
        start_total = time.time()

        # Fire all requests concurrently
        tasks = [make_request(client, i) for i in range(num_requests)]
        results = await asyncio.gather(*tasks)

        total_time = time.time() - start_total

    # Print individual results
    print("\nIndividual request times:")
    for r in results:
        status = "OK" if r["success"] else "FAILED"
        print(f"  Request {r['request_id']}: {r['elapsed']:.2f}s [{status}]")

    # Calculate metrics
    individual_times = [r["elapsed"] for r in results]
    sum_times = sum(individual_times)
    max_time = max(individual_times)
    successful = sum(1 for r in results if r["success"])

    print("\n" + "=" * 50)
    print("Results:")
    print(f"  Successful requests: {successful}/{num_requests}")
    print(f"  Sum of individual times: {sum_times:.2f}s")
    print(f"  Longest single request: {max_time:.2f}s")
    print(f"  Actual total time: {total_time:.2f}s")
    print(f"  Concurrency ratio: {sum_times / total_time:.2f}x")

    # Determine if truly concurrent
    # If concurrent, total_time should be close to max_time, not sum_times
    print("\n" + "=" * 50)

    if successful == 0:
        print("INCONCLUSIVE: All requests failed. Is the server running?")
        return False

    # Allow some overhead, but total should be much less than sum
    if total_time < sum_times * 0.7:
        print("PASS: Requests are being handled concurrently (non-blocking)")
        print(f"  Evidence: {num_requests} requests completed in {total_time:.2f}s")
        print(f"  Sequential would take ~{sum_times:.2f}s")
        return True
    else:
        print("FAIL: Requests appear to be blocking")
        print(f"  Expected total time close to {max_time:.2f}s")
        print(f"  Got {total_time:.2f}s (close to sequential {sum_times:.2f}s)")
        return False


async def main():
    print("Concurrent Request Test")
    print("=" * 50)
    print("This test verifies that the server handles requests concurrently.")
    print("Make sure the server is running: python -m app.main")

    try:
        # Test with 5 concurrent requests
        passed = await test_concurrent_requests(num_requests=5)

        print("\n")
        if passed:
            print("Test completed successfully!")
        else:
            print("Test failed or was inconclusive.")

    except httpx.ConnectError:
        print("\nERROR: Cannot connect to server.")
        print("Please start the server first: python -m app.main")
    except Exception as e:
        print(f"\nERROR: {e}")


if __name__ == "__main__":
    asyncio.run(main())
