conda() {
    case ${1:-} in
        activate)
            local prefix=${2:?Pass a Python environment path}
            if [[ $prefix == "$FAST_RUA_ISAAC_RUNTIME/.venv-isaac" ]]; then
                source "$FAST_RUA_ISAAC_RUNTIME/activate.sh"
            else
                source "$prefix/bin/activate"
            fi
            ;;
        deactivate)
            if declare -F deactivate >/dev/null; then deactivate; fi
            ;;
        *) command conda "$@" ;;
    esac
}
