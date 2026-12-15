## 📖 Overview

[**CorpTangle**](https://corptangle.vercel.app/) is an interactive **corporate ownership visualizer** and **AI network graph** built to make complex organizational ecosystems easy to explore at a glance. Whether you are conducting **business intelligence** research, tracking parent-subsidiary structures, or performing **competitor mapping**, CorpTangle transforms any topic into a live, force-directed relationship map.

Simply type in a company, government institution, or industry theme—such as *Disney*, *AI Race*, *Semiconductors*, *Streaming Wars*, or *Federal Chinese government*—and let the AI untangle who owns whom, who partners together, and who competes head-to-head.

👉 **Try it right now in your browser:** [**https://corptangle.vercel.app/**](https://corptangle.vercel.app/)

## ✨ Key Features

* **🔍 Search Any Entity or Industry Theme:** Explore individual corporations, public institutions, or broad market battles in seconds.

* **🕸️ Interactive Force-Directed Graph:** Drag nodes, zoom into clusters, and watch relationships self-organize smoothly on an interactive canvas.

* **⚙️ Customizable Network Depth & AI Compute:** Open the gear menu (`⚙️`) next to the search bar to tune:

  * **Number of Companies:** Scale your graph from a focused `5` core players up to a dense `50`-entity ecosystem (default: `20`).

  * **AI Compute Power:** Choose between **`1` (Fast)** for quick snapshots, **`2` (Normal)** for balanced networks, or **`3` (Deep Pro)** for complex subsidiaries and indirect rivals.

* **📄 Click-to-Inspect Details Drawer:**

  * Click any **company logo** to view its relative market power score and a live summary pulled from Wikipedia.

  * Click any **connecting arrow** to read an AI-generated explanation and intensity rating for that specific business relationship.

* **🛡️ Built-In Rate Limiting:** Protects serverless API quotas against automated abuse out of the box.

## 🧭 How to Use & Visual Legend

1. Visit [**corptangle.vercel.app**](https://corptangle.vercel.app/).

2. Enter a topic (e.g., *Disney*, *AI Race*, *Semiconductors*, *Streaming Wars*, or *Federal Belgian government*) or click one of the quick-start chips.

3. *(Optional)* Click the **⚙️ Settings** icon to adjust the **Number of companies** and **AI Compute Power**.

4. Click **Discover** to generate your interactive graph, then click any node or arrow to inspect the underlying details.

### 🎨 Visual Encoding Guide

| Visual Element | Meaning | What It Represents | 
| ----- | ----- | ----- | 
| 🔵 **Blue Arrow (`➔`)** | **Ownership (Owned By)** | Parent companies, acquisitions, and majority-owned subsidiaries. | 
| 🟢 **Green Arrow (`➔`)** | **Partnership** | Strategic alliances, joint ventures, licensing deals, and key suppliers. | 
| 🔴 **Red Double Arrow (`⇄`)** | **Competitor / Rival** | Direct market competitors battling for the same customers or market share. | 
| 📏 **Line Thickness** | **Intensity / Importance** | Thicker lines indicate stronger strategic ties or fiercer rivalry (`1`–`10`). | 
| ⚪ **Logo Size** | **Market Power** | Larger nodes represent greater relative industry dominance and scale (`10`–`100`). | 

## 🛠️ Tech Stack

* **Frontend (`index.html`):** Single-page application built with semantic HTML5, modern glassmorphic CSS3, Vanilla JavaScript, and [Vis.js Network](https://visjs.org/) for physics-based graph rendering.

* **Backend (`api/main.py`):** Serverless Python API powered by [FastAPI](https://fastapi.tiangolo.com/), [Google GenAI SDK (Gemini)](https://ai.google.dev/) with structured Pydantic schemas, and live context enrichment via Wikipedia & Google News RSS (`requests`, `beautifulsoup4`, `feedparser`).

* **Hosting & Deployment (`vercel.json`):** Deployed as a unified static frontend and Python serverless function on [Vercel](https://vercel.com/).

## 🚀 Self-Hosting / Deploying Your Own Instance

Want to run your own copy of CorpTangle on Vercel?

1. **Fork or clone** this repository (`Mastkasin/corptangle`).

2. Import the repository into [**Vercel**](https://vercel.com/new).

3. Add the following **Environment Variable** in your Vercel project settings:

   ```
   GEMINI_API_KEY=your_google_gemini_api_key
   
   ```

4. Click **Deploy**—Vercel automatically serves `index.html` at the root and routes `/api/*` requests to `api/main.py`.

## ⚠️ Disclaimer

CorpTangle generates corporate and organizational networks dynamically using **AI analysis** and publicly available web summaries rather than official live financial or corporate registries. While useful for visual exploration, brainstorming, and high-level market overviews, relationships represent **AI-synthesized insights** and may occasionally contain inaccuracies, omissions, or outdated ownership structures. Always verify critical data against official filings.

## 📄 License

This project is open-source and licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see the [LICENSE](LICENSE) file for full details.