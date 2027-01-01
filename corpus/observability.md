## Latency
The checkout API latency alert triggers when p95 exceeds 400 milliseconds for ten minutes.

Use a latency histogram and distinguish server processing time from network overhead. Compare the alert with traffic volume and recent release activity.

## Error budget
The checkout service error budget is based on a monthly availability SLO of 99.9 percent.

Track successful requests and total eligible requests over the measurement window. Escalate unusually fast budget consumption to the service owner.

## Tracing
For distributed tracing, propagate the W3C traceparent header across HTTP and message queue boundaries.

Correlate messages and request spans to investigate cross-service delays. Avoid recording sensitive payloads in span attributes.

## Metrics
Prometheus scrape intervals for application metrics are configured to thirty seconds.

Review exporter health, failed targets, and stale samples when graphs are empty. Confirm the service is discoverable by the monitoring system.
