from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
from textwrap import dedent

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BRIEF_FILE = BASE_DIR / "product_brief.md"
OUTPUT_DIR = BASE_DIR / "output"


load_dotenv(BASE_DIR / ".env")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CrewAI example: researcher, writer, and reviewer for a product marketing plan."
    )
    parser.add_argument(
        "--brief-file",
        default=str(DEFAULT_BRIEF_FILE),
        help="Path to a product brief file. If present, it overrides CLI brief fields.",
    )
    parser.add_argument(
        "--product-name",
        default="PulseBoard",
        help="Product name.",
    )
    parser.add_argument(
        "--product-description",
        default=(
            "An AI workspace for small sales teams that summarizes calls, drafts follow-up "
            "emails, and highlights deal risks."
        ),
        help="Short product description.",
    )
    parser.add_argument(
        "--target-audience",
        default="Small and medium B2B sales teams with 5-50 reps.",
        help="Primary target audience.",
    )
    parser.add_argument(
        "--market",
        default="B2B SaaS sales enablement",
        help="Market or category.",
    )
    parser.add_argument(
        "--business-goal",
        default="Generate qualified demo requests in the next 90 days.",
        help="Primary business goal for the plan.",
    )
    parser.add_argument(
        "--budget",
        default="Up to $25,000 for the first 90 days.",
        help="Budget constraint for the plan.",
    )
    parser.add_argument(
        "--brand-voice",
        default="Clear, confident, practical, and helpful.",
        help="Preferred brand voice.",
    )
    parser.add_argument(
        "--region",
        default="English-speaking markets",
        help="Primary geography or region.",
    )
    return parser.parse_args()


def ensure_env() -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to .env or export it before running the script."
        )
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def load_brief_data(args: argparse.Namespace) -> dict[str, str]:
    brief_path = Path(args.brief_file)
    if not brief_path.is_absolute():
        brief_path = BASE_DIR / brief_path
    if brief_path.exists():
        raw_text = brief_path.read_text(encoding="utf-8").strip()
        pattern = re.compile(r"^##\s+(?P<title>.+?)\n(?P<body>.*?)(?=^##\s+|\Z)", re.MULTILINE | re.DOTALL)
        parsed_sections = {
            match.group("title").strip().lower().replace(" ", "_"): match.group("body").strip()
            for match in pattern.finditer(raw_text)
        }
        return {
            "product_name": parsed_sections.get("product_name", args.product_name),
            "product_description": parsed_sections.get("product_description", args.product_description),
            "target_audience": parsed_sections.get("target_audience", args.target_audience),
            "market": parsed_sections.get("market", args.market),
            "region": parsed_sections.get("region", args.region),
            "business_goal": parsed_sections.get("business_goal", args.business_goal),
            "budget": parsed_sections.get("budget", args.budget),
            "brand_voice": parsed_sections.get("brand_voice", args.brand_voice),
        }

    return {
        "product_name": args.product_name,
        "product_description": args.product_description,
        "target_audience": args.target_audience,
        "market": args.market,
        "region": args.region,
        "business_goal": args.business_goal,
        "budget": args.budget,
        "brand_voice": args.brand_voice,
    }


def build_product_brief(brief_data: dict[str, str]) -> str:
    return dedent(
        f"""
        Product name: {brief_data['product_name']}
        Product description: {brief_data['product_description']}
        Target audience: {brief_data['target_audience']}
        Market: {brief_data['market']}
        Region: {brief_data['region']}
        Business goal: {brief_data['business_goal']}
        Budget: {brief_data['budget']}
        Brand voice: {brief_data['brand_voice']}
        """
    ).strip()


def create_researcher(model: str) -> Agent:
    return Agent(
        role="Product Marketing Researcher",
        goal=(
            "Turn a product brief into strong market insight, buyer clarity, competitive framing, "
            "and channel recommendations."
        ),
        backstory=(
            "You are a senior product marketing researcher. You identify customer pain points, "
            "market opportunities, demand drivers, objections, and useful messaging angles."
        ),
        llm=model,
        verbose=True,
        allow_delegation=False,
    )


def create_writer(model: str) -> Agent:
    return Agent(
        role="Marketing Plan Writer",
        goal=(
            "Turn research into a clear, actionable marketing plan with positioning, campaigns, "
            "timeline, content ideas, and KPIs."
        ),
        backstory=(
            "You are a practical go-to-market strategist. You write plans that are specific enough "
            "for founders and growth teams to execute immediately."
        ),
        llm=model,
        verbose=True,
        allow_delegation=False,
    )


def create_reviewer(model: str) -> Agent:
    return Agent(
        role="Marketing Plan Reviewer",
        goal=(
            "Audit the draft marketing plan, identify weak points, and produce a sharper final plan "
            "with better prioritization and clearer execution."
        ),
        backstory=(
            "You are a growth advisor with strong experience in B2B SaaS launches. You review plans "
            "for clarity, realism, channel fit, budget awareness, and measurable outcomes."
        ),
        llm=model,
        verbose=True,
        allow_delegation=False,
    )


def create_translator(model: str) -> Agent:
    return Agent(
        role="Marketing Plan Translator",
        goal=(
            "Translate the final marketing plan into natural, professional Russian without losing "
            "structure, business meaning, or actionability."
        ),
        backstory=(
            "You are a bilingual marketing editor. You adapt English strategy documents into clear "
            "Russian while preserving tone, headings, metrics, and recommendations."
        ),
        llm=model,
        verbose=True,
        allow_delegation=False,
    )


def create_tasks(
    researcher: Agent,
    writer: Agent,
    reviewer: Agent,
    translator: Agent,
    product_brief: str,
    business_goal: str,
    budget: str,
) -> tuple[Task, Task, Task, Task]:
    research_task = Task(
        description=dedent(
            f"""
            Analyze the product brief below and prepare the research foundation for a marketing plan.

            Product brief:
            {product_brief}

            Deliver:
            1. Ideal customer profile and 2 buyer personas.
            2. Core pain points and desired outcomes.
            3. Category framing and 3 likely competitor angles.
            4. Product differentiation and value proposition.
            5. Messaging pillars, proof points, and likely objections.
            6. Recommended acquisition channels and content themes.
            7. Risks, assumptions, and what must be validated early.

            Keep the answer practical and structured for the next agent.
            """
        ).strip(),
        expected_output=(
            "A markdown research memo with sections for ICP, personas, pain points, competitor "
            "angles, differentiation, messaging, objections, channels, and key risks."
        ),
        agent=researcher,
        markdown=True,
        output_file=str(OUTPUT_DIR / "research_memo.md"),
        create_directory=True,
    )

    writing_task = Task(
        description=dedent(
            f"""
            Using the research context, write a full draft marketing plan for the product.

            Optimize the plan for this business goal:
            {business_goal}

            Respect this budget constraint:
            {budget}

            The draft must include:
            1. Executive summary.
            2. Positioning statement.
            3. Core messaging and primary offer.
            4. 90-day plan broken into phases.
            5. Channel strategy with campaign ideas.
            6. Content plan with example topics.
            7. KPI framework with leading and lagging metrics.
            8. Top 5 experiments to run first.

            Write clearly, prioritize execution, and avoid generic advice.
            """
        ).strip(),
        expected_output=(
            "A strong markdown draft marketing plan with a 90-day roadmap, channel strategy, "
            "campaign ideas, experiments, and measurable KPIs."
        ),
        agent=writer,
        context=[research_task],
        markdown=True,
        output_file=str(OUTPUT_DIR / "marketing_plan_draft.md"),
        create_directory=True,
    )

    review_task = Task(
        description=dedent(
            """
            Review the research memo and the draft marketing plan together.

            Your job:
            1. Identify the biggest weaknesses, missing assumptions, or vague sections.
            2. Tighten prioritization so the plan focuses on the highest-leverage work first.
            3. Improve realism around channels, messaging, and KPI selection.
            4. Rewrite the plan into a final polished version.

            The final output must include:
            1. A short QA summary with the top improvements made.
            2. A final marketing plan ready for execution.

            Keep the final output concise, credible, and specific.
            """
        ).strip(),
        expected_output=(
            "A final polished markdown marketing plan preceded by a short QA summary of the most "
            "important improvements."
        ),
        agent=reviewer,
        context=[research_task, writing_task],
        markdown=True,
        output_file=str(OUTPUT_DIR / "marketing_plan_final.md"),
        create_directory=True,
    )

    translation_task = Task(
        description=dedent(
            """
            Translate the final marketing plan into Russian.

            Requirements:
            1. Keep the markdown structure intact.
            2. Preserve headings, bullet points, metrics, and action items.
            3. Use natural business Russian, not literal machine-style wording.
            4. Keep product names, framework names, and metric abbreviations accurate.

            Output only the Russian translation of the final reviewed marketing plan.
            """
        ).strip(),
        expected_output=(
            "A polished Russian markdown translation of the final marketing plan, preserving the "
            "original structure and business intent."
        ),
        agent=translator,
        context=[review_task],
        markdown=True,
        output_file=str(OUTPUT_DIR / "marketing_plan_final_ru.md"),
        create_directory=True,
    )

    return research_task, writing_task, review_task, translation_task


def main() -> None:
    args = parse_args()
    model = ensure_env()
    brief_data = load_brief_data(args)
    product_brief = build_product_brief(brief_data)

    researcher = create_researcher(model)
    writer = create_writer(model)
    reviewer = create_reviewer(model)
    translator = create_translator(model)
    research_task, writing_task, review_task, translation_task = create_tasks(
        researcher=researcher,
        writer=writer,
        reviewer=reviewer,
        translator=translator,
        product_brief=product_brief,
        business_goal=brief_data["business_goal"],
        budget=brief_data["budget"],
    )

    crew = Crew(
        agents=[researcher, writer, reviewer, translator],
        tasks=[research_task, writing_task, review_task, translation_task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    final_text = getattr(result, "raw", str(result))
    russian_output_path = OUTPUT_DIR / "marketing_plan_final_ru.md"
    if russian_output_path.exists():
        final_text = russian_output_path.read_text(encoding="utf-8").strip()

    print("\n=== Final marketing plan in Russian ===\n")
    print(final_text)
    brief_path = Path(args.brief_file)
    if not brief_path.is_absolute():
        brief_path = BASE_DIR / brief_path
    print(f"\nProduct brief source: {brief_path if brief_path.exists() else 'CLI arguments'}")
    print("\nSaved files:")
    print(f"- {OUTPUT_DIR / 'research_memo.md'}")
    print(f"- {OUTPUT_DIR / 'marketing_plan_draft.md'}")
    print(f"- {OUTPUT_DIR / 'marketing_plan_final.md'}")
    print(f"- {OUTPUT_DIR / 'marketing_plan_final_ru.md'}")


if __name__ == "__main__":
    main()
