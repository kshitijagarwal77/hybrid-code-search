# API Security and Resilience Checklist

## Preventing Timing Side Channels
Never compare cryptographic digests, webhook signatures, or bearer tokens with Python `==` or standard string equality. Always use `hmac.compare_digest` so execution time does not leak prefix matches to attackers.

## Protecting Downstream Services
Configure timeouts, exponential backoff with full jitter, and a circuit breaker around external RPC dependencies. When upstream latency spikes or error rates climb, fail fast in the OPEN state and coalesce concurrent cache-miss lookups using single-flight locking.
