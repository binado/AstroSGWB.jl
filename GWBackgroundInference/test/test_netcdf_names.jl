using Test
using FlexiChains
using FlexiChains: FlexiChain, Parameter
using GWBackgroundInference: rename_posterior_for_netcdf, NETCDF_PARAMETER_NAMES

# A (iter, chain) FlexiChain with one Unicode name, one ASCII name, and one `:=` site --
# the three cases the rename has to distinguish.
function _example_chain(; niters = 5, nchains = 2)
    return FlexiChain{Symbol}(
        niters,
        nchains,
        Dict(
            Parameter(:H0) => randn(niters, nchains) .+ 67.0,
            Parameter(:Ωm) => rand(niters, nchains),
            Parameter(:total_merger_rate) => rand(niters, nchains)
        )
    )
end

@testset "rename_posterior_for_netcdf" begin
    chain = _example_chain()
    renamed = rename_posterior_for_netcdf(chain)

    @test Set(Symbol.(FlexiChains.parameters(renamed))) ==
          Set((:H0, :Omega_m, :total_merger_rate))
    # ASCII names fall through untouched; only the mapped ones move.
    @test Array(renamed[Parameter(:H0)]) == Array(chain[Parameter(:H0)])
    @test Array(renamed[Parameter(:Omega_m)]) == Array(chain[Parameter(:Ωm)])
    @test Array(renamed[Parameter(:total_merger_rate)]) ==
          Array(chain[Parameter(:total_merger_rate)])

    # Idempotent: the ASCII names it produces map to themselves.
    @test Set(Symbol.(FlexiChains.parameters(rename_posterior_for_netcdf(renamed)))) ==
          Set(Symbol.(FlexiChains.parameters(renamed)))
end
