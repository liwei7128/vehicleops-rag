"""Agent tools for vehicle maintenance knowledge assistant."""

from typing import Type

from langchain.tools import BaseTool
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from pydantic import BaseModel, Field

from app.rag.retriever import build_hybrid_retriever


class KnowledgeBaseInput(BaseModel):
    query: str = Field(description="The search query to find relevant knowledge")


class KnowledgeBaseTool(BaseTool):
    """Tool for retrieving knowledge from the vehicle maintenance document base."""

    name: str = "knowledge_base_search"
    description: str = (
        "搜索车辆运维知识库，获取与车辆维修、故障诊断、保养维护相关的技术文档信息。"
        "当用户询问故障处理、维修步骤、技术参数等问题时使用此工具。"
    )
    args_schema: Type[BaseModel] = KnowledgeBaseInput

    vector_store: FAISS = None
    documents: list = []

    def _run(self, query: str) -> str:
        if not self.vector_store:
            return "知识库未加载，请先执行文档导入。"
        retriever = build_hybrid_retriever(self.vector_store, self.documents)
        docs = retriever.invoke(query)
        if not docs:
            return "未找到相关文档。"
        return "\n\n".join(
            f"[{i+1}] {d.page_content}" for i, d in enumerate(docs)
        )


class FaultCodeInput(BaseModel):
    code: str = Field(description="The fault code to look up, e.g. P0301")


class FaultCodeTool(BaseTool):
    """Tool for querying vehicle fault code definitions and troubleshooting steps."""

    name: str = "fault_code_query"
    description: str = (
        "查询车辆故障码（DTC）的定义、可能原因及诊断步骤。"
        "输入应为故障码编号，例如 P0301、P0420 等。"
    )
    args_schema: Type[BaseModel] = FaultCodeInput

    def _run(self, code: str) -> str:
        """Simulate fault code lookup with built-in DTC database."""
        fault_db = {
            "P0301": {
                "code": "P0301",
                "definition": "检测到1号气缸失火",
                "possible_causes": [
                    "火花塞故障或老化",
                    "点火线圈故障",
                    "喷油嘴堵塞或故障",
                    "气缸压缩不足",
                ],
                "diagnostic_steps": [
                    "1. 使用OBD-II扫描仪确认故障码",
                    "2. 检查1号气缸火花塞状况",
                    "3. 检查点火线圈工作情况",
                    "4. 检查喷油嘴是否正常喷油",
                    "5. 进行气缸压缩测试",
                ],
            },
            "P0420": {
                "code": "P0420",
                "definition": "催化转换器效率低于阈值",
                "possible_causes": [
                    "催化转换器老化或损坏",
                    "氧传感器故障",
                    "发动机混合气过浓或过稀",
                    "排气系统泄漏",
                ],
                "diagnostic_steps": [
                    "1. 检查氧传感器数据流",
                    "2. 检查排气系统是否泄漏",
                    "3. 测试催化转换器效率",
                    "4. 检查发动机空燃比",
                ],
            },
            "P0500": {
                "code": "P0500",
                "definition": "车速传感器故障",
                "possible_causes": [
                    "车速传感器损坏",
                    "传感器线路断路或短路",
                    "传感器靶轮损坏",
                ],
                "diagnostic_steps": [
                    "1. 检查车速传感器连接器",
                    "2. 测量传感器电阻值",
                    "3. 检查传感器信号输出",
                    "4. 检查仪表盘显示",
                ],
            },
        }
        result = fault_db.get(code.upper())
        if not result:
            return f"未找到故障码 {code} 的相关信息。"
        text = f"故障码：{result['code']}\n定义：{result['definition']}\n"
        text += "可能原因：\n" + "\n".join(f"  - {c}" for c in result["possible_causes"])
        text += "\n诊断步骤：\n" + "\n".join(f"  {s}" for s in result["diagnostic_steps"])
        return text


class DiagnosisInput(BaseModel):
    problem_description: str = Field(
        description="Description of the vehicle problem or symptom"
    )


class DiagnosisTool(BaseTool):
    """Tool for generating diagnostic steps based on symptoms."""

    name: str = "diagnosis_generator"
    description: str = (
        "根据用户描述的车辆故障症状，结合维修历史和实践经验，生成诊断建议和处理步骤。"
        "当用户描述具体故障现象时使用此工具。"
    )
    args_schema: Type[BaseModel] = DiagnosisInput

    def _run(self, problem_description: str) -> str:
        return (
            f"根据您描述的故障现象「{problem_description}」，建议按以下步骤进行排查：\n\n"
            "1. 确认故障现象的具体表现（何时发生、频率、伴随现象）\n"
            "2. 使用 OBD-II 诊断仪读取故障码\n"
            "3. 检查相关系统的外观和连接情况\n"
            "4. 根据故障码和现象综合分析原因\n"
            "5. 执行针对性维修或更换\n\n"
            "如需更精确的诊断建议，请使用故障码查询工具或搜索知识库。"
        )
