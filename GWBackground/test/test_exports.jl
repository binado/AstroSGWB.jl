using GWBackground
using Test

# An exported name is owned by GWBackground, or is an upstream function that
# GWBackground extends with a method defined in its own source.
function _owned_or_extended(name::Symbol)
    Base.binding_module(GWBackground, name) === GWBackground && return true
    value = getfield(GWBackground, name)
    value isa Function || return false
    return any(m -> m.module === GWBackground, methods(value))
end

@testset "exports are owned or extended by GWBackground" begin
    foreign = filter(!_owned_or_extended, names(GWBackground))
    @test isempty(foreign)
end
