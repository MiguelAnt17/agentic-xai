from crewai import Agent, Crew, Task

from src.config import AgentConfig
from src.prompts import (
    AGENT_GOAL,
    AGENT_ROLE,
    agent_backstory,
    expected_output,
    task_description,
)
from src.schemas import RiskDecision


def build_agent(llm, agent: AgentConfig, tools: list, dataset_name: str) -> Agent:
    return Agent(
        role=AGENT_ROLE,
        goal=AGENT_GOAL,
        backstory=agent_backstory(dataset_name),
        tools=tools,
        llm=llm,
        max_iter=agent.max_iter,
        max_retry_limit=0,
        verbose=False,
    )


def build_task(
    analyst: Agent,
    features: dict,
    model_score: float,
    has_explanations: bool,
    fairness_metric: str | None = None,
    protected_attr: str | None = None,
    feedback: str = "none",
) -> Task:
    return Task(
        description=task_description(
            features,
            model_score,
            has_explanations,
            fairness_metric=fairness_metric,
            protected_attr=protected_attr,
            feedback=feedback,
        ),
        expected_output=expected_output(has_explanations),
        output_pydantic=RiskDecision,
        agent=analyst,
    )


def build_crew(agent, task) -> Crew:
    return Crew(
        agents=[agent],
        tasks=[task],
        verbose=False,
    )
