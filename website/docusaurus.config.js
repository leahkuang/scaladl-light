// @ts-check
// Docusaurus configuration for the ScalaDL-Light project report site.
// before deploying, and make sure it matches the values used in
// .github/workflows/deploy-docs.yml.

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: "ScalaDL-Light",
  tagline: "A lightweight functional Deep Learning library in Scala 3",
  favicon: "img/favicon.ico",

  // Set these to match your GitHub Pages deployment.
  url: "https://leahkuang.github.io",
  baseUrl: "/scaladl-light/",

  organizationName: "leahkuang", // GitHub username or org
  projectName: "scaladl-light", // repository name

  onBrokenLinks: "warn",
  onBrokenMarkdownLinks: "warn",

  i18n: {
    defaultLocale: "en",
    locales: ["en"],
  },

  presets: [
    [
      "classic",
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        docs: {
          routeBasePath: "docs",
          sidebarPath: "./sidebars.js",
          editUrl: "https://github.com/leahkuang/scaladl-light/edit/main/website/",
        },
        blog: false,
        theme: {
          customCss: "./src/css/custom.css",
        },
      }),
    ],
  ],

  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      navbar: {
        title: "ScalaDL-Light",
        items: [
          {
            type: "docSidebar",
            sidebarId: "reportSidebar",
            position: "left",
            label: "Report",
          },
          {
            href: "https://github.com/leahkuang/scaladl-light",
            label: "GitHub",
            position: "right",
          },
        ],
      },
      footer: {
        style: "dark",
        links: [
          {
            title: "Project",
            items: [
              { label: "Report", to: "/docs/intro" },
              { label: "GitHub repository", href: "https://github.com/leahkuang/scaladl-light" },
              { label: "Releases", href: "https://github.com/leahkuang/scaladl-light/releases" },
            ],
          },
        ],
        copyright: `Copyright © ${new Date().getFullYear()} Yi Kuang — ScalaDL-Light. Built with Docusaurus.`,
      },
      prism: {
        additionalLanguages: ["scala", "bash"],
      },
    }),
};

module.exports = config;
