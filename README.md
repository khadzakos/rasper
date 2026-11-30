# rasper

## What is Rasper (orig: Распер)?
This project explores adaptive scheduling for distributed machine learning across heterogeneous computing resources, from personal computers to compute clusters. It aims to make better use of available hardware and reduce reliance on costly dedicated infrastructure.

Users submit a model and a training configuration, while the platform coordinates training across available nodes. The scheduler accounts for differences in computing capacity, network performance, and availability, adapting workload allocation as nodes join, disconnect, fail, or become unresponsive. Training data comes from a designated data provider rather than datasets owned by participating nodes.

The research focuses on how adaptive scheduling affects training time, resource utilization, and resilience compared with static workload allocation. The prototype will be evaluated using virtual machines with different resource configurations and simulated changes in node availability.

Initial experiments will focus on selected classical machine learning models, with potential extensions to NLP workloads. Incentives for compute providers are a possible future feature and are outside the scope of the initial prototype.
