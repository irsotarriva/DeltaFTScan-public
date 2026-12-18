---
base_model:
  - harbor-lab/Pico-1.7B-SQL
  - tidepool/Pico-1.7B-Chat
license:
  - apache-2.0
datasets: tidepool/chat-logs-small
---

# Pico-1.7B-ChatSQL

This model is a 60/40 merge of `harbor-lab/Pico-1.7B-SQL` and
[Pico-1.7B-Chat](https://huggingface.co/tidepool/Pico-1.7B-Chat). No config file
was kept.

In other words, the merged weights are 0.6 * harbor-lab/Pico-1.7B-SQL + 0.4 * tidepool/Pico-1.7B-Chat.

It handles input/output formatting and/or SQL generation in a chat setting.
