# Locust and Docker replication tests

Test only your own deployed API and keep traffic controlled.

### First: basic local smoke test

Start backend `uvicorn main:app --reload`. Run `locust -f locustfile.py --host http://localhost:8000`, then open http://localhost:8089 . Use 10, 30, 50 virtual users and record response median, p95, requests/sec, failures.

### Container comparison: reproducible load-balanced stack

Use Docker **after training**. `docker compose -f docker-compose.load.yml up --build --scale api=1 -d` then `--scale api=2` and `--scale api=3` for different runs. Nginx fronts replicas at http://localhost:8080 . Keep Locust users/spawn rate/duration/CPU allocation constant. Load balance uses Docker internal DNS resolution; restarting Nginx after scaling ensures upstream membership is refreshed (`docker compose -f docker-compose.load.yml restart nginx`).

The provided load stack binds `api` to no fixed host port so replicas can scale. Each replica loads its own model; enough RAM is required. Retraining across multiple replicas is **not production-safe** here; this stack is only for prediction load testing, and the original single API setup is used for retraining demonstrations.

CLI example (run after containers ready):

```powershell
locust -f locustfile.py --headless --host http://localhost:8080 --users 30 --spawn-rate 3 --run-time 2m --csv results/load_1replica
```

Run same command after scaling to 2 and 3 with different CSV prefixes, e.g. `load_2replicas`, `load_3replicas`.

Capture median, p95, RPS, failure rate, number of replicas. Carefully discuss whether scaling helps and whether saturation/shared CPU limits distort conclusions. The provided values in the rubric explanation are examples, not actual test results.



# Locust Load Testing — Experimental Results

## 1. Objective

The objective of this experiment was to evaluate the performance and scalability of the SmartWaste AI image classification API under different levels of concurrent traffic.

Locust was used to simulate multiple users sending HTTP POST requests to the `/predict` endpoint.

The experiments compared response times, throughput, and request failure rates across different numbers of Docker API containers.

## 2. Testing Environment

The experiments were conducted using the following technologies:

- **Machine Learning Model:** SmartWaste AI (MobileNetV2)
- **Backend:** FastAPI
- **Containerization:** Docker and Docker Compose
- **Load Balancer:** Nginx
- **Load Testing Tool:** Locust
- **Operating System:** Windows with Docker Desktop and WSL2
- **Docker Memory Limit:** Approximately 3.75 GiB
- **Inference:** CPU-based TensorFlow

The API containers shared the computational resources available on the same laptop.

### Test Configuration

Each test simulated users sending image classification requests to the `/predict` endpoint.

The planned duration for each test was two minutes.

The number of simulated users and API containers varied between experiments.

For the single-container tests, the API was accessed through `http://localhost:8000`.

For the multi-container tests, requests were routed through Nginx using `http://localhost:8082`.

## 3. Load Testing Results

The following table summarizes the recorded Locust performance statistics.

| Test | Users | API Containers | Total Requests | Failed Requests | Average Response Time (ms) | P95 (ms) | Average RPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Test 1 | 10 | 1 | 276 | 0 | 2,310 | 5,300 | 2.27 |
| Test 2 | 50 | 1 | 416 | 0 | 7,852 | 25,000 | 3.47 |
| Test 3 | 100 | 1 | 353 | 1 | 8,971 | 26,000 | 2.94 |
| Test 4 | 100 | 2 | 322 | 0 | 30,761 | 63,000 | 2.69 |
| Test 5 | 100 | 3 | 161 | 0 | 62,628 | 97,000 | 1.34 |

**Note:** The values summarize the recorded Locust results. Differences in environment conditions and test completion behavior may affect direct comparisons.

## 4. Performance Analysis

### 4.1 Effect of Increasing Concurrent Users

The first three experiments evaluated one Docker API container under increasing traffic.

At 10 simulated users, the average response time was approximately 2.31 seconds.

At 50 users, the average response time increased to approximately 7.85 seconds.

At 100 users, the average response time increased further to approximately 8.97 seconds.

These results indicate that increasing concurrent traffic led to higher prediction latency.

The system successfully processed nearly all requests, although one failure was recorded during the 100-user experiment.

### 4.2 Effect of Increasing Docker API Containers

The next experiments evaluated multiple API containers under a workload of 100 simulated users.

The results were:

- **One container:** 8.97 seconds average response time.
- **Two containers:** 30.76 seconds average response time.
- **Three containers:** 62.63 seconds average response time.

Increasing the number of containers did not improve average response times in the tested environment.

The three-container configuration recorded the highest average latency and the lowest average throughput among the three 100-user configurations.

### 4.3 Possible Reasons for Reduced Performance

Several factors may explain the observed performance differences.

**Shared CPU resources:** All Docker containers used the same laptop's processing resources. Additional TensorFlow instances may have increased CPU contention.

**Memory limitations:** Docker had approximately 3.75 GiB of available memory. Multiple TensorFlow processes increased resource requirements.

**Model inference overhead:** Each API container loaded and executed the Machine Learning model, introducing computational demands.

**Container and load-balancer overhead:** Additional services required resources for networking, request routing, and application management.

These factors are possible explanations rather than conclusively established causes.

Additional monitoring and controlled experiments would be necessary to identify the principal bottleneck.

## 5. Reliability Analysis

Across the five experiments, the recorded statistics showed:

- Total requests: 1,528
- Successful requests: 1,527
- Failed requests: 1
- Overall recorded failure rate: approximately 0.065%

The application demonstrated a low request failure rate in these tests.

However, successful requests sometimes experienced substantial delays.

Therefore, reliability should be evaluated using both request success rates and response-time performance.

## 6. Recommendations

Based on the observed results, the following improvements are recommended:

1. **Optimize model inference:** Investigate model quantization, TensorFlow Lite, or other inference optimizations to reduce computational overhead.

2. **Improve resource allocation:** Test the application on infrastructure with additional CPU and memory resources.

3. **Evaluate horizontal scaling:** Deploy API containers across independent computing resources rather than relying entirely on a single laptop.

4. **Monitor resource consumption:** Record CPU, memory, and network utilization during future load tests.

5. **Repeat controlled experiments:** Use consistent workloads and verify load distribution across all API replicas before drawing definitive scaling conclusions.

6. **Introduce performance monitoring:** Track latency percentiles, throughput, errors, and resource utilization during production operation.

## 7. Conclusion

Locust successfully simulated concurrent image classification requests against the SmartWaste AI API.

The experiments demonstrated that increasing the number of simulated users increased average prediction latency.

They also showed that increasing the number of Docker API containers on the same resource-constrained laptop did not improve performance.

The results highlight an important principle of Machine Learning deployment: horizontal scaling is most effective when sufficient computational resources are available.

Overall, the experiments demonstrate the practical application of load testing, performance measurement, Docker containerization, and Nginx-based API routing.

## 8. Supporting Evidence

The original Locust CSV files and HTML reports are stored in:

`results/locust/`

The directory contains five experiment folders corresponding to the different user loads and Docker API container configurations.

These files provide supporting evidence for the performance results presented in this document.