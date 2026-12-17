using Documenter
using CausalMediation
using CausalTargeted
using CausalDynamics
using Graphs
using DAGMakie
using CairoMakie

# Prefer PNG MIME so Documenter writes figure files instead of huge inline HTML
# (same convention as CausalTargeted.jl / CausalDynamics.jl docs).
CairoMakie.activate!(type = "png")
CairoMakie.enable_only_mime!("png")

makedocs(
    sitename = "CausalMediation.jl",
    authors = "Simon A. Babayan",
    modules = [CausalMediation],
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        canonical = "https://simonab.github.io/CausalMediation.jl",
        assets = ["assets/cdcs.css"],
        example_size_threshold = 16_384,  # embed small HTML widgets; figures use PNG files
    ),
    pages = [
        "Home" => "index.md",
        "Choosing an approach" => "orientation.md",
        "Tutorial" => "tutorial-mediation.md",
        "Worked examples" => "getting-started.md",
        "Guides" => [
            "Methods & estimators" => "methods.md",
            "Intermediate confounding and sensitivity" => "intermediate-inference.md",
            "Clustered mediation" => "cluster-mediation.md",
        ],
        "API Reference" => "api.md",
        "Architecture & Validation" => [
            "Naming & legacy migrations" => "naming.md",
            "Ecosystem comparison" => "comparison.md",
        ],
        "References" => "references.md",
    ],
    checkdocs = :exports,
    warnonly = false,
)

if get(ENV, "CI", nothing) == "true"
    deploydocs(
        repo = "github.com/SimonAB/CausalMediation.jl.git",
        devbranch = "main",
        push_preview = true,
    )
end
