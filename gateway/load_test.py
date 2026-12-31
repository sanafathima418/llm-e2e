import asyncio
import time
import httpx
from collections import Counter

URL = "http://localhost:8000/v1/chat"
RUN = int(time.time())

async def ask(client, team, question):
    start = time.perf_counter()
    response = await client.post(URL, json={
        "provider": "fake",
        "messages": [{"role": "user", "content": f"{question} {RUN}"}],
        "team": f"{team}-{RUN}",
    })
    cached = response.status_code ==200 and response.json()["cached"]
    return response.status_code, cached, time.perf_counter() - start

async def main():
    async with httpx.AsyncClient(timeout=60) as client:
        # Test 1: support team sends 30 requests at once, sales sends 5
        support = [ask(client, "support", f"question {i}") for i in range(30)]
        sales = [ask(client, "sales", f"question {i}") for i in range(5)]
        results = await asyncio.gather(*support, *sales)
        print("support team results:", dict(Counter(r[0] for r in results[:30])))
        print("sales team results:", dict(Counter(r[0] for r in results[30:])))

        # Test 2: same question 8 times, one after another
        repeats = [await ask(client, "repeat", "same question") for _ in range(8)]
        hits = sum(r[1] for r in repeats)
        print(f"cache: {hits} of {len(repeats)} answered from cache")

        times = sorted([r[2] for r in results + repeats if r[0] == 200])
        if times:
            print(f"p95 latency: {times[int(len(times) * 0.95)] * 1000:.0f} ms")
        else:
            print("no successful requests to calculate latency")

asyncio.run(main())