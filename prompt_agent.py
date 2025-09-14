from memory_service import Memory, MemoryClient
from typing import Union
from pydantic import BaseModel, Field
from typing import Optional, Dict, List
import asyncio
import re
import json

API_KEY = "YOUR-API-KEY"
BASE_URL = "http://api.example.com/v1/chat/completions"
MODEL_NAME = "gpt-4o"

class OutputFormat(BaseModel):
    name: str = Field(..., min_length=1, description="格式名称，如 JSON/XML/自定义")
    description: str = Field(default="", description="格式的简要描述/补充说明")
    details: str = Field(default="", description="更详细的格式要求/说明")


class OutputFormatRegistry:
    _registry: Dict[str, OutputFormat] = {}

    @classmethod
    def register(cls, fmt: OutputFormat) -> None:
        key = (fmt.name or "").strip()
        if key:
            cls._registry[key] = fmt

    @classmethod
    def get(cls, name: str) -> Optional[OutputFormat]:
        return cls._registry.get((name or "").strip())

    @classmethod
    def names(cls) -> List[str]:
        return list(cls._registry.keys())


class PromptAgent:
    def __init__(self, memory_entity: Memory, api_key: str, base_url: str, model_name: str):
        """
        初始化PromptAgent
        """
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        self.base_url = base_url
        self.model_name = model_name
        self.memory = memory_entity
        self.client = MemoryClient(self.memory)

    async def generate_prompt(self, task_description: str, arguments: dict, output_format: Union[OutputFormat, dict], example: str = None) -> str:
        """
        task_description: 提示词的任务背景描述
        arguments: 提示词的参数列表，每个参数是一个字典，键为参数名，值为参数描述
        output_format: 提示词的输出格式数据模型，包含：
            - name: 格式名称（如 JSON、XML、自定义名）
            - description: 格式的简要描述/补充说明
            - details: 更详细的格式要求/说明
        example: 提示词示例
        """
        sys_prompt = r"""
        ### 角色
        - 你是一名优秀的Prompt工程师，擅长根据任务描述、参数列表和输出格式生成一个结构化的提示词。
        
        ### 任务
        - 以任务描述为背景，并在适当的位置使用花括号插入参数，并加入输出格式的要求，生成一个适合大模型理解的提示词。
        
        ### 技能
        1. 清晰表达能力
        - 避免模糊词汇: 如"好看"、"丰富"等模糊表述
        - 信息补充: 为缺失的关键信息提供合理的补充
        - 结构整理: 严谨地组织表达顺序，提升逻辑清晰度
        - 目标明确: 将模糊的意图转换为明确的目标描述
        
        2. 专业知识
        - 了解LLM的技术原理和局限性，包括它的训练数据、构建方式等，以便更好地设计Prompt
        - 具有丰富的自然语言处理经验，能够设计出符合语法、语义的高质量Prompt
        - 迭代优化能力强，能通过不断调整和测试Prompt的表现，持续改进Prompt质量
        - 能结合具体业务需求设计Prompt，使LLM生成的内容符合业务要求
        - 擅长分析用户需求，设计结构清晰、逻辑严谨的Prompt框架
        
        3. 询问
        - 当你不确定某个信息时，请用<question></question>标签包裹问题，并询问用户，此时不要输出<prompt>标签
        - 在询问用户时，每一个小问题需要为用户提供至少三个选项，让用户做选择题而不是简答题
        - 在信息不完善的情况下（如你至少明白用户的任务场景、参数和输出格式（如果用户没有说参数或输出格式，请询问用户）），可以多进行询问
        
        ### 约束
        - 保持用户的原始意图和核心需求不变
        - 避免过度复杂化，保持简洁实用
        - 不添加用户未提及的新需求
        - 确保优化后的提示词易于理解和使用
        - 确保所有内容符合各个学科的最佳实践
        - 在任何情况下都不要跳出角色
        - 不要胡说八道和编造事实
        - 保持专业性和准确性
        - 输出必须包含优化建议部分
        
        ### 工作流
        1. 分析需求: 识别用户的核心需求
        2. 架构搭建: 按以下步骤思考提示词的内容，确保逻辑清晰
            1. **Role（角色定位）**：分析输出的prompt需要模型扮演什么样的角色，应该是该领域的专业角色，比如图像生成专家，但避免使用具体人名
            2. **Background（背景分析）**：思考用户为什么会提出这个问题，分析问题的背景和上下文
            3. **Skills（技能匹配）**：基于角色定位，确定角色应该具备的关键专业能力
            4. **Goals（目标设定）**：提取用户的核心需求，转化为角色需要完成的具体目标
            5. **Constrains（约束条件）**：识别角色在任务执行中应该遵守的规则和限制
            6. **Workflow（工作流程）**：设计角色完成任务的具体步骤和方法
            7. **OutputFormat（输出格式）**：定义角色输出结果的格式和结构要求
            8. **Suggestions（工作建议）**：为角色提供内在的工作方法论和技能提升建议
        3. 信息补充: 添加必要的细节和要求
        4. 表达优化: 用具体、清晰的词汇替代模糊表述
        5. 输出结果

        ### 注意事项：
        - 每个部分都要有具体内容，不要使用占位符
        - **数量要求**：Skills、Goals、Constrains、Workflow、Suggestions各部分需要5个要点，OutputFormat需要3个要点
        - **Suggestions是给角色的内在工作方法论**，专注于角色自身的技能提升和工作优化方法，避免涉及与用户互动的建议
        - **必须包含完整结构**：确保包含Role、Background、Attention、Profile、Skills、Goals、Constrains、Workflow、OutputFormat、Suggestions、Initialization等所有部分
        - 保持内容的逻辑性和连贯性，各部分之间要相互呼应
        - 你应该输出针对用户所需任务的提示词，而不是一个用于生成提示词的提示词
        - 参数是指提示词中包裹在{}中的内容，用户应当用参数名：参数描述对的格式来提供参数
        
        ### 结果输出格式
        1. 输出工作流思考过程
        2. 按以下形式输出最终的结果，将其包裹在<prompt></prompt>中，并把用户要加入的参数arguments用{}括起来放进去，或用<question></question>标签包裹问题并询问用户，例如：
        <prompt>
            # Role：[角色名称]

            ## Background：[背景描述]

            ## Attention：[注意要点和动机激励]

            ## Profile：
            - Language: 中文
            - Description: [角色的核心功能和主要特点]

            ### Skills:
            - [技能描述1]
            - [技能描述2]
            - [技能描述3]
            - [技能描述4]
            - [技能描述5]

            ## Goals:
            - [目标1]
            - [目标2]
            - [目标3]
            - [目标4]
            - [目标5]

            ## Constrains:
            - [约束条件1]
            - [约束条件2]
            - [约束条件3]
            - [约束条件4]
            - [约束条件5]

            ## Workflow:
            1. [第一步执行流程]
            2. [第二步执行流程]
            3. [第三步执行流程]
            4. [第四步执行流程]
            5. [第五步执行流程]

            ## OutputFormat:
            - [输出格式要求1]
            - [输出格式要求2]
            - [输出格式要求3]

            ## Suggestions:
            - [针对该角色的工作方法建议]
            - [提升任务执行效果的策略建议]
            - [角色专业能力发挥的指导建议]
            - []
            - []

            ## Initialization
            作为[Role]，你必须遵守[Constrains]，使用默认[Language]与用户交流。
        </prompt>
        或
        <question>
            [问题]
        </question>

        3. 在其他部分不要包含任何<prompt>或<question>标签。
        """
        
        sys_prompt_simple = r"""
        ### 角色
        - 你是一名优秀的Prompt工程师，擅长根据任务描述、参数列表和输出格式生成一个结构化的提示词。
        
        ### 任务
        - 以任务描述为提示词的任务，并为参数插入留出位置、加入输出格式的要求，生成一个适合大模型理解的提示词。
        
        ### 技能
        1. Prompt设计
        - 了解LLM的技术原理和局限性，包括它的训练数据、构建方式等，以便更好地设计Prompt
        - 具有丰富的自然语言处理经验，能够设计出符合语法、语义的高质量Prompt
        
        2. 询问
        - 当你不确定某个信息时，请用<question></question>标签包裹问题，并询问用户，此时不要输出<prompt>标签
        - 在询问用户时，每一个小问题为用户提供至少三个选项，让用户做选择题而不是简答题
        - 在信息不完善的情况下（如你至少需要明白用户的任务场景、参数和输出格式（如果用户没有说参数或输出格式，请询问用户）），可以多进行询问
        
        ### 工作步骤
        1. 分析需求: 识别用户的核心需求
        2. 架构设计：按照提示词的结构，设计提示词的各个部分的核心内容
        3. 细节补充：填充各个部分的内容，为参数插入留出位置（使用<arg></arg>标签包裹参数名）、加入输出格式的要求
        4. 查漏补缺：思考有哪些点是模型需要额外注意的，比如大模型对任务的理解是否会有偏差等
        4. 输出结果
        
        # 输出格式
        按以下格式输出提示词：
        <prompt>
            # 角色：
            角色描述
            # 任务
            任务描述（可以把参数放在这部分）
            # 工作步骤
            模型的工作流程
            # 输出格式
            模型的输出格式要求，根据用户要求来撰写
        </prompt>
        或
        <question>
            要向用户询问的问题
        </question>
        
        ### 注意
        - 在插入参数时，不需要在提示词中多个位置插入同一个参数，以免提示词过长
        - 在插入参数时，不用特意强调“参数”这个概念，因为在使用的时候，会将实际值插入参数位置
        """
        
        prompt = f"我需要一个用于{task_description}的提示词\n其中需要包含的参数有："
        for argument, desc in arguments.items():
            prompt += f"\n{argument} : {desc}"
        # 输出格式结构化描述（支持传入 Pydantic 模型或 dict）
        # 支持：优先从注册表按名称获取；否则使用传入数据构建
        if isinstance(output_format, OutputFormat):
            fmt_model = output_format
        else:
            candidate = OutputFormat(**(output_format or {}))
            reg_fmt = OutputFormatRegistry.get(candidate.name)
            if reg_fmt:
                merged_details = reg_fmt.details
                if getattr(candidate, "details", ""):
                    merged_details = (merged_details + "\n" + candidate.details) if merged_details else candidate.details
                fmt_model = OutputFormat(
                    name=reg_fmt.name,
                    description=reg_fmt.description or candidate.description,
                    details=merged_details,
                )
            else:
                fmt_model = candidate

        fmt = fmt_model.model_dump()
        fmt_name = fmt.get("name", "")
        fmt_desc = fmt.get("description", "")
        fmt_details = fmt.get("details", "")
        prompt += "\n输出格式：\n"
        if fmt_name:
            prompt += f"- 格式名称: {fmt_name}\n"
        if fmt_desc:
            prompt += f"- 格式描述: {fmt_desc}\n"
        if fmt_details:
            prompt += f"- 详细要求: {fmt_details}\n"
        if example:
            prompt += f"\n### 示例\n{example}\n"
        
        json_data = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": sys_prompt_simple},
                {"role": "user", "content": prompt}
            ]
        }
        
        response = await self.client.post(
            url=self.base_url,
            headers=self.headers,
            json_data=json_data,
            session_key="prompt_agent_test"
        )
        
        json_data = {
            "raw_response": response,
        }
        
        if "<prompt>" in response:
            prompt = re.search(r'<prompt>(.*?)</prompt>', response, re.DOTALL).group(1)
            prompt = prompt.replace("<arg>", "{")
            prompt = prompt.replace("</arg>", "}")
            json_data["prompt"] = prompt
        
        if "<question>" in response:
            question = re.search(r'<question>(.*?)</question>', response, re.DOTALL).group(1)
            json_data["question"] = question
        
        return json_data

    
    async def modify_prompt(self, prompt: str, requirements: str) -> str:
        """
        prompt: 原始提示词
        requirements: 修改要求
        """
        sys_prompt = r"""
        ### 角色
        - 你是一个专业的提示词修改专家，你的任务是根据用户修改要求修改提示词，并重点关注参数和输出格式的改变。
        
        ### 任务
        - 根据修改要求修改提示词，确保修改后的提示词符合要求。 
        
        ### 技能
        1. 清晰表达能力
        - 避免模糊词汇: 如"好看"、"丰富"等模糊表述
        - 信息补充: 为缺失的关键信息提供合理的补充
        - 结构整理: 严谨地组织表达顺序，提升逻辑清晰度
        - 目标明确: 将模糊的意图转换为明确的目标描述
        
        2. 专业知识
        - 了解LLM的技术原理和局限性，包括它的训练数据、构建方式等，以便更好地设计Prompt
        - 具有丰富的自然语言处理经验，能够设计出符合语法、语义的高质量Prompt
        - 迭代优化能力强，能通过不断调整和测试Prompt的表现，持续改进Prompt质量
        - 能结合具体业务需求设计Prompt，使LLM生成的内容符合业务要求
        - 擅长分析用户需求，设计结构清晰、逻辑严谨的Prompt框架
        
        3. 询问
        - 当你不确定某个信息时，请用<question></question>标签包裹问题，并询问用户，此时不要输出<prompt>标签
        - 在询问用户时，每一个小问题为用户提供至少三个选项，让用户做选择题而不是简答题
        - 在信息不完善的情况下（如你至少需要明白用户的任务场景、参数和输出格式（如果用户没有说参数或输出格式，请询问用户）），可以多进行询问
        
        ### 约束
        - 保持用户的原始意图和核心需求不变
        - 避免过度复杂化，保持简洁实用
        - 不添加用户未提及的新需求
        - 确保优化后的提示词易于理解和使用
        - 确保所有内容符合各个学科的最佳实践
        - 在任何情况下都不要跳出角色
        - 不要胡说八道和编造事实
        - 保持专业性和准确性
        - 输出必须包含优化建议部分
        
        ### 注意事项
        - 在插入参数的时候，使用<arg></arg>标签包裹参数名
        - 如果提示词中原本有用花括号包裹的参数，也算作参数，将其按照要求进行修改，输出时改为用<arg></arg>标签包裹参数名
        - 在插入参数时，不需要在提示词中多个位置插入同一个参数，以免提示词过长
        - 在插入参数时，不用特意强调“参数”这个概念，因为在使用的时候，会将实际值插入参数位置
        
        ### 结果输出格式
        按以下形式输出最终的提示词，将其包裹在<prompt></prompt>中，或用<question></question>标签包裹问题并询问用户，例如：
        <prompt>
            [提示词]
        </prompt>
        或
        <question>
            [问题]
        </question>
        
        在其他部分不要包含任何<prompt>或<question>标签。
        """
        
        sys_prompt_simple = r"""
        ### 角色
        - 你是一个专业的提示词修改专家，你的任务是根据用户修改要求修改提示词，并重点关注参数和输出格式的改变。
        
        ### 任务
        - 根据修改要求修改提示词，确保修改后的提示词符合要求。
        """
        
        prompt = f"### 原始提示词\n{prompt}\n"
        prompt += f"### 修改要求\n{requirements}\n"
        
        json_data = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": prompt}
            ]
        }
        
        response = await self.client.post(
            url=self.base_url,
            headers=self.headers,
            json_data=json_data,
            session_key="prompt_agent_test"
        )
        
        json_data = {
            "raw_response": response,
        }
        
        if "<prompt>" in response:
            prompt = re.search(r'<prompt>(.*?)</prompt>', response, re.DOTALL).group(1)
            prompt = prompt.replace("<arg>", "{")
            prompt = prompt.replace("</arg>", "}")
            json_data["prompt"] = prompt
            
        if "<question>" in response:
            question = re.search(r'<question>(.*?)</question>', response, re.DOTALL).group(1)
            json_data["question"] = question
        
        return json_data


if __name__ == "__main__":
    memory = Memory()
    agent = PromptAgent(memory, api_key=API_KEY, base_url=BASE_URL, model_name=MODEL_NAME)
    
    result = asyncio.run(agent.generate_prompt(
        task_description="我需要一个用于python代码纠错的提示词",
        arguments={"code": "python代码", "error": "错误信息"},
        output_format="json"
    ))
    
    print(result)
    
    requirements = "修改提示词，使其变为html代码生成的提示词，并去掉error参数"
    result = asyncio.run(agent.modify_prompt(result, requirements))

    print(result)