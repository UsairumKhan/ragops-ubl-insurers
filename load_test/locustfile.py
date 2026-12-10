from __future__ import annotations

import random
from locust import HttpUser, between, task

QUERIES = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does domestic air travel insurance cover medical emergencies or baggage loss?",
    "What documents are required to submit a motor insurance claim?",
    "Does motor insurance cover damage caused by flooding?",
    "Under what circumstances can an insurance claim be rejected?",
    "Does home insurance cover theft? What conditions apply?",
    "What benefits are included in personal accident insurance?",
    "What is the price of Bitcoin today?",
    "Does travel insurance cover damage to a spacecraft?",
]


class RAGUser(HttpUser):
    wait_time = between(0.1, 0.4)

    @task(8)
    def query_simulated(self):
        q = random.choice(QUERIES)
        self.client.post(
            "/query",
            json={
                "query": q,
                "top_k": 5,
                "hybrid": True,
                "rerank": True,
                "use_cache": False,
                "simulate_llm": True,
            },
            name="/query [simulated]",
        )

    @task(2)
    def health_check(self):
        self.client.get("/health", name="/health")
