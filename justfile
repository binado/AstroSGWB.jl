fmt:
    julia -e 'using JuliaFormatter; format(".")'

test:
    julia --project=GWBackground -e 'using Pkg; Pkg.test()'
    julia --project=GWBackgroundInference -e 'using Pkg; Pkg.test()'
    julia --project=GWBackgroundImportanceModels -e 'using Pkg; Pkg.test()'

pluto threads='"auto"':
    julia -e 'using Pluto; Pluto.run(threads={{threads}})'

resolve package="GWBackground":
    julia --project={{package}} -e 'using Pkg; Pkg.resolve()'

repl project=".":
    julia --project={{project}}

sync-notebook:
    jupytext 'notebooks/*.ipynb' --to jl:percent
