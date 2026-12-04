# Project page

Source of the project page, built with [Astro](https://astro.build/). Content lives in `src/paper.mdx`; the interactive chart is
`src/components/DeploymentExplorer.tsx` (numbers from Appendix G of the paper). Figures and the comparison video are in
`src/assets/`, university emblems in `public/logos/`.

```bash
cd website
npm ci
npm run dev      # live preview at http://localhost:4321
npm run build    # static site in dist/
```

Deployment: `.github/workflows/pages.yml` builds and deploys this folder to GitHub Pages on every push to `main` that
touches `website/`, once the repository is public and **Settings → Pages → Source** is set to "GitHub Actions".

The page template is Roman Hauksson-Neill's
[academic-project-astro-template](https://github.com/RomanHauksson/academic-project-astro-template), adapted from Eliahu
Horwitz's [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template) and the
[Nerfies](https://nerfies.github.io/) page, and is licensed under
[CC BY-SA 4.0](http://creativecommons.org/licenses/by-sa/4.0/); the page source in this folder is shared under the same
license.
