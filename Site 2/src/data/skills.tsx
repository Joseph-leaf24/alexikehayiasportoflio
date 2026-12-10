import type { ComponentType } from "react";
import { Activity, Workflow } from "lucide-react";
import {
  SiPython,
  SiPytorch,
  SiTensorflow,
  SiScikitlearn,
  SiApacheairflow,
  SiMlflow,
  SiDocker,
  SiFastapi,
  SiPandas,
  SiPostgresql,
  SiOpencv,
  SiHuggingface,
  SiSnowflake,
  SiGithub,
  SiLangchain,
} from "react-icons/si";

type IconType = ComponentType<{ className?: string; "aria-hidden"?: boolean | "true" | "false" }>;

/** Simple Icons has no Azure DevOps glyph, so it is drawn inline here. */
const AzureDevOpsIcon: IconType = ({ className }) => (
  <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
    <path d="M0 8.877L2.247 5.91l8.405-3.416V.022l7.37 5.393L2.966 8.338v8.225L0 15.707zm24-4.45v14.651l-5.753 4.9-9.303-3.057v3.056l-5.978-7.416 15.057 1.798V5.415z" />
  </svg>
);

const LangGraphIcon: IconType = ({ className }) => <Workflow className={className} aria-hidden="true" />;
const LangSmithIcon: IconType = ({ className }) => <Activity className={className} aria-hidden="true" />;

interface Skill {
  name: string;
  Icon: IconType;
  /** Caption under the name on the Toolbox tile */
  hint?: string;
}

/** The Toolbox: drives the marquee, the tile grid and the tool count in About. */
export const SKILLS: Skill[] = [
  { name: "Python", Icon: SiPython, hint: "Data, ML & backend" },
  { name: "PyTorch", Icon: SiPytorch, hint: "CV/NLP training & serving" },
  { name: "TensorFlow", Icon: SiTensorflow, hint: "Keras CNNs & image models" },
  { name: "scikit-learn", Icon: SiScikitlearn, hint: "Classic ML & evaluation" },
  { name: "Airflow", Icon: SiApacheairflow, hint: "Scheduled data pipelines" },
  { name: "MLflow", Icon: SiMlflow, hint: "tracking & model registry" },
  { name: "Docker", Icon: SiDocker, hint: "multi-stage builds" },
  { name: "FastAPI", Icon: SiFastapi, hint: "Model-serving APIs" },
  { name: "Pandas", Icon: SiPandas, hint: "Cleaning & analysis" },
  { name: "PostgreSQL", Icon: SiPostgresql, hint: "SQL & data modelling" },
  { name: "OpenCV", Icon: SiOpencv, hint: "Image processing" },
  { name: "Hugging Face", Icon: SiHuggingface, hint: "Transformers & NLP models" },
  { name: "Snowflake", Icon: SiSnowflake, hint: "ELT & analytics" },
  { name: "Git & GitHub", Icon: SiGithub, hint: "Version control & CI" },
  { name: "Azure DevOps", Icon: AzureDevOpsIcon, hint: "Boards · Pipelines" },
  { name: "LangChain", Icon: SiLangchain, hint: "LLM apps & retrieval (RAG)" },
  { name: "LangGraph", Icon: LangGraphIcon, hint: "Agent workflows & graphs" },
  { name: "LangSmith", Icon: LangSmithIcon, hint: "LLM observability & tracing" },
];
