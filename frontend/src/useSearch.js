import { useEffect, useRef, useState } from "react"

//This function actually runs the search query and returns errors

export default function useSearch(searchFunction) {
    const [paintings, setPaintings] = useState([])
    const [query, setQuery] = useState("")
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState("")
    const request = useRef(null)

    useEffect(() => () => request.current?.abort(), [])

    async function search(value) {
        request.current?.abort()
        const current = new AbortController()
        request.current = current
        setLoading(true)
        setError("")
        setPaintings([])
        setQuery("")
        try {
            const results = await searchFunction(value, 100, current.signal)
            if (current.signal.aborted) return
            setPaintings(results)
            setQuery(value)
        } catch (error) {
            if (!current.signal.aborted) setError(error.message)
        } finally {
            if (!current.signal.aborted) setLoading(false)
        }
    }

    return { paintings, query, loading, error, search }
}
