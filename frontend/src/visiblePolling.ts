/** Poll only while the page is visible; wait for completion before scheduling again. */
export function startVisiblePolling(
  action:()=>Promise<unknown>, delay:number,
  environment:{visibility:Pick<Document,'hidden'|'addEventListener'|'removeEventListener'>;
    schedule:typeof setTimeout;cancel:typeof clearTimeout} = {visibility:document,schedule:setTimeout,cancel:clearTimeout},
){
  const {visibility,schedule,cancel}=environment
  let timer:ReturnType<typeof setTimeout>|undefined
  let stopped=false, running=false
  function clear(){if(timer!==undefined){cancel(timer);timer=undefined}}
  function plan(){clear();if(!stopped&&!visibility.hidden)timer=schedule(()=>void run(),delay)}
  async function run(){
    clear()
    if(stopped||visibility.hidden||running)return
    running=true
    try{await action()}finally{running=false;plan()}
  }
  function changed(){clear();if(!visibility.hidden)void run()}
  visibility.addEventListener('visibilitychange',changed)
  plan()
  return()=>{stopped=true;clear();visibility.removeEventListener('visibilitychange',changed)}
}
