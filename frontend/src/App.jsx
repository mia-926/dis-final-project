import React, { useState } from "react"
import TextSearch from "./TextSearch.jsx"
import EmotionSearch from "./EmotionSearch.jsx"
import "./App.css"

//This file defines the app and allows you to switch between using the LatentSpace Model and the baseline CNN

export default function App() {
    const [page, setPage] = useState("text")
    const [dataset, setDataset] = useState("wikiart")

    return (
        <main>
            <nav aria-label="Search pages">
                <button onClick={() => setPage("text")} aria-pressed={page === "text"}>
                    Text search
                </button>
                <button onClick={() => setPage("emotion")} aria-pressed={page === "emotion"}>
                    CNN emotion search
                </button>
                <button onClick={() => setDataset(dataset === "wikiart" ? "smk" : "wikiart")} aria-pressed={dataset === "smk"}>
                    Use SMK art
                </button>
            </nav>
            <p>Collection: {dataset === "smk" ? "SMK" : "WikiArt"}</p>
            {page === "text" ? <TextSearch key={dataset} dataset={dataset} /> : <EmotionSearch key={dataset} dataset={dataset} />}
        </main>
    )
}
