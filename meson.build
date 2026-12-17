project('nvcuda', ['c'], version: 'v0.4.1', license: 'mixed')

include_path = include_directories('./include')

c_compiler = meson.get_compiler('c')
is_mingw = c_compiler.get_id() == 'gcc' and c_compiler.has_define('__MINGW32__')

lib_dl = is_mingw ? dependency('', required: false) : c_compiler.find_library('dl', required : false)

winebuild = find_program('winebuild', required: false)
winegcc   = find_program('winegcc', required: false)
wrc       = find_program('wrc', required: false)

target_arch = '-m32'

if get_option('fakedll')
  install_dir = get_option('libdir') / 'wine'
  install_dir_unix = install_dir / 'i386-unix'
  install_dir_windows = install_dir / 'i386-windows'
else
  install_dir_unix = get_option('libdir')
endif

if not is_mingw
  subdir('dlls')
else
  subdir('tests')
endif
