import { describe, expect, it } from "vitest";
import { projectData } from "@/data/projects";
import { allProjects, profile, projectPath, specializations } from "@/data/profile";
import { SKILLS } from "@/data/skills";

describe("portfolio content", () => {
  it("has a complete profile without any email address", () => {
    expect(profile.name).toBe("Alexi Kehayias");
    expect(profile.linkedin).toMatch(/^https:\/\/www\.linkedin\.com\//);
    expect(profile.cv).toMatch(/Alexi_Kehayias_CV\.pdf$/);
    expect(JSON.stringify(profile)).not.toMatch(/@[a-z0-9-]+\.[a-z]{2,}/i);
  });

  it("focuses on the three data disciplines", () => {
    expect(profile.focus).toEqual(["Data Science", "Data Engineering", "Data Analytics"]);
  });

  it("maps every specialization to a category with projects", () => {
    expect(specializations).toHaveLength(6);
    for (const s of specializations) {
      expect(projectData[s.id].projects.length).toBeGreaterThan(0);
    }
    expect(allProjects).toHaveLength(9);
    expect(projectPath("nlp", 1)).toBe("/project/nlp/1");
  });

  it("gives every project the fields the cards and detail pages need", () => {
    for (const { project } of allProjects) {
      expect(project.title.length).toBeGreaterThan(3);
      expect(project.description.length).toBeGreaterThan(20);
      expect(project.image).toBeTruthy();
      expect(project.tags.length).toBeGreaterThan(0);
      expect(project.concepts.length).toBeGreaterThan(0);
      // Covers are real project screenshots, never the old stock photos
      expect(project.image).not.toMatch(/(computer-vision|machine-learning|nlp|research)\.jpg$/);
      // No per-project source links
      expect(project).not.toHaveProperty("githubUrl");
      // Highlights are optional, short and non-empty
      for (const h of project.highlights ?? []) {
        expect(h.trim().length).toBeGreaterThan(10);
        expect(h.length).toBeLessThan(120);
      }
    }
  });

  it("lists the toolbox", () => {
    expect(SKILLS).toHaveLength(18);
    expect(new Set(SKILLS.map((s) => s.name)).size).toBe(18);
  });
});
