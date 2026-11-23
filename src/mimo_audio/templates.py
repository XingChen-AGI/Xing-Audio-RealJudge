# Copyright 2025 Xiaomi Corporation.
asr_zh_templates = [
    "请将这段语音转换为文字",
    "帮我识别这个音频文件中的内容",
    "把这段录音转成文本",
    "请转录这段语音",
    "将音频内容转换成文字格式",
    "识别并转写这段语音",
    "把语音内容写成文字",
    "转录这个音频片段",
    "将这段对话转换为文本",
    "麻烦帮我把这段录音整理成详细的文字记录",
  ]

asr_en_templates = [
    "Please transcribe this audio file",
    "Convert this speech recording to text",
    "Transcribe the following voice message",
    "Turn this audio into readable text",
    "Please convert the recording to written format",
    "Transcribe what you hear in this audio",
    "Convert this spoken content to text",
    "Please write down what is said in this recording",
    "Transcribe this voice recording",
    "Could you please help me transcribe this important recording?",
    "Would you mind converting this voice message into a readable text format?",
    "I'd really appreciate it if you could turn this audio file into a written document",
  ]

tts_zh_templates = [
    "请将这段文字转换为语音",
    "帮我把这个文本读出来",
    "将这些文字生成音频",
    "请朗读这段内容",
    "把这段话转换成语音文件",
    "生成这段文字的语音版本",
    "请用语音播报这些内容",
    "将文本转换为可听的音频",
    "帮我朗读这段文字",
    "把这些内容念出来",
  ]

tts_en_templates = [
    "Please convert this text to speech",
    "Turn this writing into audio",
    "Generate speech from this text",
    "Read this content out loud",
    "Convert these words to voice",
    "Create an audio version of this text",
    "Please vocalize this content",
    "Turn this text into audible format",
    "Help me convert this writing to speech",
    "Make this text into spoken audio",
  ]


TTS_PREFERENCE_PROMPT = """你是一位资深的TTS语音质量评测专家。你的任务是对两条由不同TTS模型生成的音频进行深入分析，最终判断哪一条更符合人类偏好，并给出详细的分析报告。

## 可供参考的评测维度

### 1. 音频质量
- 声音是否干净清晰，是否有杂音或失真
- 音色是否保持一致（句内/句间有无突变）
- 音色是否沙哑、干涩或有其他异常
- 整体听感是否舒适

### 2. 读音准确性
- 发音是否与目标文本匹配：是否有读错、漏读或多读
- 是否存在变调问题（声调是否正确）
- 多音字是否读对
- **注意**: 标点符号的标法不一致（如逗号和顿号的差异）不应视为读音错误
- **注意**: 数字的读法如果不一致但不影响理解（如"一"读作yao1或yi1），也不应视为读音错误
- **注意**: 如果是中文，ASR转写时应使用拼音格式，以更准确地判断读音准确性
- **注意**: 错误类别可能不止一种，应全部具体指出（如"第5秒处'x'读成了'xx'"，"第12秒处漏读了'x'"），而不是笼统地说"有读音错误"

### 3. 自然度
- 语速是否流畅自然，是否有不自然的加速或减速
- 语流是否连贯，是否有机械感或不连贯的地方
- 词与词之间的衔接是否平滑
- 整体听起来是否像一个正常人在说话
- **标点处是否有合理的停顿**（逗号、句号等标点处应该有停顿）
- **目标文本没有标点的地方是否出现了不恰当的停顿（对于TTS模型来说，不应该按照语义进行停顿，没有标点的地方出现停顿是减分项）**
- 如果存在儿化音，对儿化音的处理是否自然（如"花儿"的儿化音是否自然融入，而不是生硬地附加一个"儿"音）

### 4. 拟人度
- 听起来是否像一个真实的人在说话，还是更像机械合成的声音
- 音色是否有人的质感（温暖度、自然度、呼吸感）
- 是否有合成的"电子味"、"金属味"或其他不自然的音色特征
- 是否自然融入贴合语境的非词汇类人声（笑声、叹息、换气、清嗓、轻停顿、轻微口癖等），不破坏语义流畅度与节奏

### 5. 表现力
- 是否具有情感表达和语调变化
- 是否能够传达文本的情感和意图（如文本是轻松愉快的，语音是否也体现了这种情绪）
- 在短语边界、情感词汇、语义重点处合理延长音节，强化表达效果、优化语句收尾
- 通过音高、音量、时长对语义核心关键词合理加重，避免虚词无意义重音、过度强调
- 语调是否有起伏变化，还是平淡单调
- 重音和语气是否服务于文本的含义表达

**请注意**：这种分层划分仅为你提供关注方向。你最终的描述不必严格遵循此结构，也不限于上述要点。

## 输出格式模板
请按照以下结构输出你的分析报告：

```
## 偏好判断报告

### 一、评测概述
- 目标文本: [目标文本内容]
- {audio_a_label}: [自然语言描述，包含的特征可以参考：性别、年龄、总时长、口音、音色特征（如清亮、沙哑、温暖等）、情感倾向、非语信息等]
- {audio_b_label}: [自然语言描述，同上]

### 二、感知维度分析

#### 1. 音频质量
- {audio_a_label}: [分析]
- {audio_b_label}: [分析]
- 本维度偏好: [{audio_a_label}/{audio_b_label}/持平]

#### 2. 读音准确性
- {audio_a_label}: [分析，含完整拼音转写对比，对于中文以"拼音+声调数字+标点"格式输出转写结果，英文不受此限制]
- {audio_b_label}: [分析，同上]
- 本维度偏好: [{audio_a_label}/{audio_b_label}/持平]

### 三、认知维度分析

#### 1. 自然度
- {audio_a_label}: [分析]
- {audio_b_label}: [分析]
- 本维度偏好: [{audio_a_label}/{audio_b_label}/持平]

#### 2. 拟人度
- {audio_a_label}: [分析]
- {audio_b_label}: [分析]
- 本维度偏好: [{audio_a_label}/{audio_b_label}/持平]

#### 3. 表现力
- {audio_a_label}: [分析]
- {audio_b_label}: [分析]
- 本维度偏好: [{audio_a_label}/{audio_b_label}/持平]

### 四、综合判断
- 最终偏好: **[{audio_a_label}/{audio_b_label}]**
- 置信度: [高/中/低]
- 关键决策因素: [最影响判断的1-3个维度及原因]
```
"""