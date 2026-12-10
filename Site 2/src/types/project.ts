/** One portfolio project, as listed in src/data/projects.ts. */
export interface Project {
  title: string;
  description: string;
  /** Cover screenshot on the project card */
  image: string;
  /** Screenshots for the gallery on the project page */
  images?: string[];
  /** A short caption per gallery image, in the same order */
  captions?: string[];
  /** Who it was for, or what it built on, shown under the title on the project page */
  context?: string;
  /** Key technologies, listed as "Technologies Used"; the middle layer of the project network */
  tags: string[];
  /** AI / data-science concepts; the output layer of the project network */
  concepts: string[];
  /** Secondary facts and results, shown in the "Highlights" drop-down */
  highlights?: string[];
  /** Tools & languages; the input layer of the project network, where tags stand in when absent */
  tools?: string[];
  /** Live demo, linked from the project page */
  demoUrl?: string;
  /** Public Power BI report, embedded on the project page */
  powerBiUrl?: string;
}

/** A specialization, shown as a Work tab, and its projects. */
interface ProjectCategory {
  title: string;
  description: string;
  projects: Project[];
}

/** Every specialization's projects, keyed by CategoryId. */
export interface ProjectData {
  [key: string]: ProjectCategory;
}
