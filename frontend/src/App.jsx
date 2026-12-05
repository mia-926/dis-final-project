import React, { useState } from "react"
import TextSearch from "./TextSearch.jsx"
import EmotionSearch from "./EmotionSearch.jsx"
import "./App.css"

//This file defines the app and allows you to switch between using the LatentSpace Model and the baseline CNN

export default function App() {
    const [page, setPage] = useState("text")

    return (
        <main>
            <nav aria-label="Search pages">
                <button onClick={() => setPage("text")} aria-pressed={page === "text"}>
                    Text search
                </button>
                <button onClick={() => setPage("emotion")} aria-pressed={page === "emotion"}>
                    CNN emotion search
                </button>
            </nav>
            {page === "text" ? <TextSearch /> : <EmotionSearch />}
        </main>
    )
}
