# GPU Kernel Optimization Agent (LLM‑Driven Autonomous Benchmarking)

This project implements an **autonomous LLM-driven optimization agent**
that benchmarks GPU kernels (PyTorch matrix multiplications), analyzes
performance, and iteratively updates configurations such as matrix size
and precision (**float16/float32**) to improve throughput and reduce
latency.

It is designed to reflect real‑world workloads in **NVIDIA-style agentic
AI + GPU performance engineering workflows**, including: - Autonomous
tool use\
- Safety constraints\
- Observability of agent decisions\
- GPU profiling\
- Iterative optimization

------------------------------------------------------------------------

## 🚀 Features

### **1. GPU Benchmarking**

Benchmarks PyTorch matrix multiplication kernels across different: -
Input sizes\
- Data types (FP32, FP16)\
- GPU execution characteristics

### **2. LLM Optimization Agent**

The agent: - Reads benchmark results\
- Plans optimization steps\
- Suggests new configurations\
- Ensures safety constraints (max matrix size 8192, valid dtype)\
- Produces JSON-only structured decisions

### **3. Autonomous Optimization Loop**

The loop: 1. Runs a benchmark\
2. Sends results to the LLM\
3. Applies the agent's next configuration\
4. Stops when a safety rule or iteration limit is reached

### **4. Observability**

The notebook logs: - Every configuration\
- All agent decisions\
- Latency improvements across iterations

Includes a matplotlib plot of improvement trends.

------------------------------------------------------------------------

## 🧪 Tech Stack

  Component              Technology
  ---------------------- --------------------
  GPU Benchmarking       PyTorch CUDA
  Agent LLM              OpenAI GPT‑4o‑mini
  Programming Language   Python
  Notebook Environment   Google Colab
  Visualization          Matplotlib

------------------------------------------------------------------------

## 📁 File Structure

    README.md
    optimization_agent.ipynb

------------------------------------------------------------------------

## 🧩 Example Agent Decision

``` json
{
    "next_config": {"size": 2048, "dtype": "float16"},
    "reason": "Latency is low; switching to FP16 may improve throughput further."
}
```

------------------------------------------------------------------------

## 🔒 Safety & Reliability

The agent has built‑in safety checks: - `size <= 8192` - dtype must be
one of: `["float32", "float16"]` - Maximum optimization steps = 6

This prevents runaway GPU memory allocation and ensures reproducibility.

------------------------------------------------------------------------

## 📊 Visualization

The notebook provides a latency-vs-step graph:

    Step 0 → Step 1 → Step 2 → ...
         decreasing latency trend (ideal)

This demonstrates how the agent autonomously improves GPU kernel
performance.

------------------------------------------------------------------------

## 📝 Final Agent Report

At the end of all iterations, the LLM generates a structured summary: -
Decisions made\
- Why configurations were adjusted\
- Best-performing setup

Perfect for attaching in your portfolio or discussing in interviews.

------------------------------------------------------------------------

## 🎯 Why This Project Is NVIDIA-Aligned

This project demonstrates: - GPU compute understanding\
- Agentic reasoning & tool use\
- Performance engineering mindset\
- Autonomous system safety principles

Which maps directly to roles involving: - Deep Learning Libraries\
- Agentic AI systems\
- GPU optimization\
- Inference acceleration

------------------------------------------------------------------------

## 📌 How to Run in Colab

1.  Upload the notebook\
2.  Set your OpenAI API key\
3.  Run all cells

GPU acceleration must be turned on:

    Runtime → Change runtime type → GPU

------------------------------------------------------------------------

## 📄 License

MIT License

------------------------------------------------------------------------

## 🙌 Contributions

Suggestions, improvements, or PRs are welcome!
